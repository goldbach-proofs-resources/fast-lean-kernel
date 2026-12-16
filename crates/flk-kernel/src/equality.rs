//! Structural alpha-equality (`same_syntax`) and full Lean 4 definitional
//! equality (`eq` / `compare`) directly in the unified `Val` domain.

use rustc_hash::FxHashSet as Set;

use super::locals::merge;
use super::source::{DeclKind, TAG_APP, TAG_BVAR, TAG_CONST, TAG_LAM};
use super::{Check, Scope, V2Error, Val, ABS, MAX_SEMANTIC_DEPTH, NATIVE_DEPTH_LIMIT, R, V};

impl Check<'_> {
    /// Strict alpha comparison without unfolding or proof irrelevance.
    /// Uses an explicit heap worklist so arbitrarily deep recursor/projection types
    /// never overflow native stack space.
    pub(crate) fn same_syntax(&mut self, root_a: V, root_b: V) -> R<bool> {
        if root_a == root_b {
            return Ok(true);
        }
        enum Task {
            Compare(V, V),
            Mark(V, V),
        }
        let mut seen: Set<(V, V)> = Set::default();
        let mut stack: Vec<Task> = vec![Task::Compare(root_a, root_b)];

        while let Some(task) = stack.pop() {
            match task {
                Task::Mark(a, b) => {
                    seen.insert((a, b));
                }
                Task::Compare(mut a, mut b) => {
                    // Peel binder telescopes inline without pushing extra stack tasks.
                    loop {
                        if a == b || seen.contains(&(a, b)) {
                            break;
                        }
                        self.steps += 1;
                        if self.steps >= self.budget {
                            return Err(V2Error::BudgetExhausted);
                        }
                        match (self.node(a), self.node(b)) {
                            (Val::Const(l, u), Val::Const(r, v)) => {
                                if l != r || !self.h.levels.same_args(u, v)? {
                                    return Ok(false);
                                }
                                break;
                            }
                            (Val::Sort(l), Val::Sort(r)) => {
                                if !self.h.levels.eq(l, r)? {
                                    return Ok(false);
                                }
                                break;
                            }
                            (Val::App(f, _, n), Val::App(g, _, m)) => {
                                if n != m {
                                    return Ok(false);
                                }
                                stack.push(Task::Mark(a, b));
                                for i in (0..n as usize).rev() {
                                    let ai = self.slice(a)[i];
                                    let bi = self.slice(b)[i];
                                    if ai != bi {
                                        stack.push(Task::Compare(ai, bi));
                                    }
                                }
                                a = f;
                                b = g;
                                continue;
                            }
                            (Val::Lam(d, s), Val::Lam(e, t)) | (Val::Pi(d, s), Val::Pi(e, t)) => {
                                stack.push(Task::Mark(a, b));
                                if d != e {
                                    stack.push(Task::Compare(d, e));
                                }
                                let x = if (s.0 & ABS) != 0 {
                                    s.0 & !ABS
                                } else if (t.0 & ABS) != 0 {
                                    t.0 & !ABS
                                } else {
                                    self.local(d)
                                };
                                a = self.inst(s, x)?;
                                b = self.inst(t, x)?;
                                continue;
                            }
                            (Val::Let(d, x, t), Val::Let(e, y, u)) => {
                                stack.push(Task::Mark(a, b));
                                if t != u {
                                    stack.push(Task::Compare(t, u));
                                }
                                if x != y {
                                    stack.push(Task::Compare(x, y));
                                }
                                a = d;
                                b = e;
                                continue;
                            }
                            (Val::Proj(n, i, x), Val::Proj(m, j, y)) => {
                                if n != m || i != j {
                                    return Ok(false);
                                }
                                stack.push(Task::Mark(a, b));
                                a = x;
                                b = y;
                                continue;
                            }
                            (Val::Str(m), Val::Str(n)) => {
                                if self.p.strings[m as usize] != self.p.strings[n as usize] {
                                    return Ok(false);
                                }
                                break;
                            }
                            (Val::Big(m), Val::Big(n)) => {
                                if self.big(m) != self.big(n) {
                                    return Ok(false);
                                }
                                break;
                            }
                            (Val::Small(m), Val::Small(n)) => {
                                if m != n {
                                    return Ok(false);
                                }
                                break;
                            }
                            (Val::Local(..), _)
                            | (_, Val::Local(..))
                            | (Val::Sort(_), _)
                            | (Val::Const(..), _)
                            | (Val::App(..), _)
                            | (Val::Pi(..), _)
                            | (Val::Lam(..), _)
                            | (Val::Let(..), _)
                            | (Val::Proj(..), _)
                            | (Val::Small(_), _)
                            | (Val::Big(_), _)
                            | (Val::Str(_), _) => return Ok(false),
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    #[inline]
    pub(crate) fn eq(&mut self, a: V, b: V) -> R<bool> {
        if a == b {
            return Ok(true);
        }
        let key = (a.min(b), a.max(b));
        if let Some(&v) = self.h.equal.get(&key) {
            return Ok(v);
        }
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.eq_iter(a, b);
        }
        self.start()?;
        let res = self.compare(a, b);
        self.depth -= 1;
        let yes = res?;
        self.h.equal.insert(key, yes);
        Ok(yes)
    }

    fn eq_binders(&mut self, mut d: V, mut s: Scope, mut e: V, mut t: Scope, is_pi: bool) -> R<bool> {
        loop {
            if !self.eq(d, e)? {
                return Ok(false);
            }
            let x = self.eigen(d, merge(self.scope_top(s), self.scope_top(t)));
            let l = self.inst(s, x)?;
            let r = self.inst(t, x)?;
            if l == r {
                return Ok(true);
            }
            match (is_pi, self.node(l), self.node(r)) {
                (true, Val::Pi(nd, ns), Val::Pi(ne, nt))
                | (false, Val::Lam(nd, ns), Val::Lam(ne, nt)) => {
                    d = nd;
                    s = ns;
                    e = ne;
                    t = nt;
                    continue;
                }
                _ => return self.eq(l, r),
            }
        }
    }

    fn case_major(&self, v: V) -> Option<usize> {
        let Val::Const(k, _) = self.node(self.head(v)) else {
            return None;
        };
        match self.p.get(k)?.kind {
            DeclKind::Rec(i) => Some(self.p.recs[i as usize].major()),
            DeclKind::Def { rhs, .. } => {
                let mut e = self.p.expr(rhs);
                let mut binders = 0usize;
                while e.tag() == TAG_LAM {
                    binders += 1;
                    e = self.p.expr(e.b());
                }
                if e.tag() != TAG_APP {
                    return None;
                }
                let arg = self.p.expr(e.b());
                if arg.tag() != TAG_BVAR {
                    return None;
                }
                let mut arity = 0usize;
                while e.tag() == TAG_APP {
                    arity += 1;
                    e = self.p.expr(e.a());
                }
                if e.tag() == TAG_CONST {
                    if let DeclKind::Rec(i) = self.p.get(e.a())?.kind {
                        if arity == self.p.recs[i as usize].major() + 1 {
                            return binders.checked_sub(arg.b() as usize + 1);
                        }
                    }
                }
                None
            }
            DeclKind::Axiom
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_) => None,
        }
    }

    fn case_split(&self, a: V, b: V) -> bool {
        let Some(pos) = self.case_major(a) else {
            return false;
        };
        let Some(&major) = self.slice(a).get(pos) else {
            return false;
        };
        if self.slice(b).get(pos) != Some(&major) {
            return false;
        }
        match self.node(self.head(major)) {
            Val::Const(c, _) => self.p.ctor(c).is_some(),
            Val::Small(0) => true,
            Val::Sort(_)
            | Val::Local(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_) => false,
        }
    }

    fn different_tags(&self, x: V, y: V) -> bool {
        if x == y || self.top(x) != 0 || self.top(y) != 0 {
            return false;
        }
        match (self.node(self.head(x)), self.node(self.head(y))) {
            (Val::Small(i), Val::Small(j)) => i != j,
            (Val::Const(f, _), Val::Const(g, _)) if f != g => {
                self.p.ctor(f).is_some() && self.p.ctor(g).is_some()
            }
            (Val::Const(..), Val::Const(..)) => {
                self.slice(x).iter().zip(self.slice(y)).any(|(&l, &r)| {
                    l != r && matches!((self.node(l), self.node(r)), (Val::Small(_), Val::Small(_)))
                })
            }
            _ => false,
        }
    }

    fn can_speculate_app(&self, a: V, b: V) -> bool {
        if self.slice(a).len() != self.slice(b).len() {
            return false;
        }
        if let Val::Const(n, _) = self.node(self.head(a)) {
            if let Some(DeclKind::Rec(i)) = self.p.get(n).map(|d| d.kind) {
                let rec = &self.p.recs[i as usize];
                let pos = rec.major();
                if self.slice(a).get(pos) != self.slice(b).get(pos)
                    && !rec
                        .rules
                        .first()
                        .and_then(|rule| self.p.ctor(rule.ctor))
                        .and_then(|ctor| self.p.get(ctor.induct))
                        .is_some_and(|family| self.p.returns_type(family.ty))
                {
                    return false;
                }
            }
        }
        !(self.budget != u64::MAX
            && ((self.top(a) != 0
                && self.top(b) != 0
                && self
                    .slice(a)
                    .iter()
                    .zip(self.slice(b))
                    .any(|(&x, &y)| self.different_tags(x, y)))
                || (self.slice(a).iter().zip(self.slice(b)).any(|(&x, &y)| {
                    x != y
                        && (matches!(self.node(x), Val::Lam(..))
                            || matches!(self.node(y), Val::Lam(..)))
                }) && self.case_split(a, b))))
    }

    /// Collect differing argument pairs for `(a, b)` ordered from highest cost to lowest
    /// cost so `Vec::pop()` visits the cheapest (fastest-refuting) pair first, matching `eq_args`.
    fn collect_ordered_diff_args(&self, a: V, b: V) -> Vec<(V, V)> {
        let sa = self.slice(a);
        let sb = self.slice(b);
        let mut pairs: Vec<(V, V)> = Vec::new();
        for (&x, &y) in sa.iter().zip(sb.iter()) {
            if x != y {
                pairs.push((x, y));
            }
        }
        if pairs.len() > 1 {
            let numeric_head = self.numeric(a);
            // Sort descending by cost so `pop()` yields cheapest first.
            pairs.sort_by_key(|&(x, y)| std::cmp::Reverse(self.arg_pair_cost(x, y, numeric_head)));
        }
        pairs
    }

    fn speculate(&mut self, a: V, b: V, congr: bool) -> R<Option<bool>> {
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return Ok(None);
        }
        if congr && !self.can_speculate_app(a, b) {
            return Ok(None);
        }
        if self.budget != u64::MAX {
            if !congr {
                return Ok(None);
            }
            return self.eq_args(a, b).map(Some);
        }
        let saved_steps = self.steps;
        let saved_depth = self.depth;
        self.budget = self.steps + 3072;
        let res = if congr {
            self.eq_args(a, b)
        } else {
            self.eq(a, b)
        };
        let expired = self.steps >= self.budget;
        self.budget = u64::MAX;
        self.depth = saved_depth;
        match res {
            Ok(v) if !expired => Ok(Some(v)),
            Ok(_) | Err(V2Error::BudgetExhausted) => {
                // Abandoned speculation did not advance the outer comparison; charge a
                // bounded slice so one failed trial cannot trip `steps >= 3072`, while
                // repeated failed trials still escalate to `compute()` promptly.
                self.steps = saved_steps.saturating_add(256);
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    fn proof_argument(&mut self, x: V) -> R<bool> {
        match self.node(self.head(x)) {
            Val::Const(n, _) => match self.p.get(n).map(|d| d.kind) {
                Some(DeclKind::Thm(_)) => return Ok(true),
                Some(DeclKind::Ind(_)) => return Ok(false),
                Some(
                    DeclKind::Axiom
                    | DeclKind::Def { .. }
                    | DeclKind::Opaque(_)
                    | DeclKind::Quot(_)
                    | DeclKind::Ctor(_)
                    | DeclKind::Rec(_),
                )
                | None => {}
            },
            Val::Sort(_) | Val::Small(_) | Val::Big(_) | Val::Str(_) | Val::Pi(..) => {
                return Ok(false);
            }
            Val::Local(..) | Val::App(..) | Val::Lam(..) | Val::Let(..) | Val::Proj(..) => {}
        }
        let ty = self.known_type(x)?;
        if matches!(self.node(ty), Val::Sort(_)) {
            return Ok(false);
        }
        self.prop(ty)
    }

    #[inline]
    fn arg_pair_cost(&self, x: V, y: V, numeric_head: bool) -> u8 {
        if self.is_scalar(x) || self.is_scalar(y) {
            return 0;
        }
        match (self.node(self.head(x)), self.node(self.head(y))) {
            (Val::Const(nx, _), Val::Const(ny, _))
                if nx != ny
                    && self.p.ctor(nx).is_some()
                    && self.p.ctor(ny).is_some() =>
            {
                return 0;
            }
            _ => {}
        }
        if numeric_head || self.numeric(x) || self.numeric(y) {
            let px = self.is_pure_nat_val(x);
            let py = self.is_pure_nat_val(y);
            if px && py {
                return 1;
            }
            if px || py {
                return 2;
            }
        }
        if self.delta_height(x).is_none() && self.delta_height(y).is_none() {
            return 3;
        }
        4
    }

    fn eq_args(&mut self, a: V, b: V) -> R<bool> {
        let f = self.head(a);
        let g = self.head(b);
        let n = self.slice(a).len();
        if n != self.slice(b).len() {
            return Ok(false);
        }
        if f != g {
            match (self.node(f), self.node(g)) {
                (Val::Const(k, u), Val::Const(l, v))
                    if k == l && self.h.levels.same_args(u, v)? => {}
                (Val::Proj(k, i, x), Val::Proj(l, j, y))
                    if k == l && i == j && self.eq(x, y)? => {}
                _ => return Ok(false),
            }
        }
        if n <= 1 {
            if n == 1 {
                let x = self.slice(a)[0];
                let y = self.slice(b)[0];
                if x != y && !self.proof_argument(x)? && !self.eq(x, y)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        // Collect differing argument pairs in O(1) without calling `proof_argument` eagerly
        // (avoids running `known_type`/`whnf` on trailing arguments when an earlier arg refutes).
        let mut inline_pairs = [(0u32, 0u32); 8];
        let mut inline_len = 0usize;
        let mut heap_pairs: Vec<(V, V)> = Vec::new();
        {
            let sa = self.slice(a);
            let sb = self.slice(b);
            for i in 0..n {
                let x = sa[i];
                let y = sb[i];
                if x == y {
                    continue;
                }
                if heap_pairs.is_empty() && inline_len < inline_pairs.len() {
                    inline_pairs[inline_len] = (x, y);
                    inline_len += 1;
                } else {
                    if heap_pairs.is_empty() {
                        heap_pairs.reserve(n);
                        heap_pairs.extend_from_slice(&inline_pairs[..inline_len]);
                    }
                    heap_pairs.push((x, y));
                }
            }
        }
        if heap_pairs.is_empty() {
            if inline_len == 0 {
                return Ok(true);
            }
            if inline_len == 1 {
                let (x, y) = inline_pairs[0];
                if !self.proof_argument(x)? && !self.eq(x, y)? {
                    return Ok(false);
                }
                return Ok(true);
            }
            let numeric_head = self.numeric(a);
            let mut scored = [(0u8, 0u32, 0u32); 8];
            let mut needs_sort = false;
            let mut prev_cost = 0u8;
            for i in 0..inline_len {
                let (x, y) = inline_pairs[i];
                let cost = self.arg_pair_cost(x, y, numeric_head);
                if i > 0 && cost < prev_cost {
                    needs_sort = true;
                }
                prev_cost = cost;
                scored[i] = (cost, x, y);
            }
            if needs_sort {
                for i in 1..inline_len {
                    let key = scored[i];
                    let mut j = i;
                    while j > 0 && scored[j - 1].0 > key.0 {
                        scored[j] = scored[j - 1];
                        j -= 1;
                    }
                    scored[j] = key;
                }
            }
            for &(_, x, y) in &scored[..inline_len] {
                if !self.proof_argument(x)? && !self.eq(x, y)? {
                    return Ok(false);
                }
            }
        } else {
            let numeric_head = self.numeric(a);
            let mut scored: Vec<(u8, V, V)> = heap_pairs
                .into_iter()
                .map(|(x, y)| (self.arg_pair_cost(x, y, numeric_head), x, y))
                .collect();
            scored.sort_by_key(|&(cost, _, _)| cost);
            for (_, x, y) in scored {
                if !self.proof_argument(x)? && !self.eq(x, y)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn matching_projection(&mut self, field: V, original: V) -> R<Option<V>> {
        let Val::Proj(name, index, _) = self.node(field) else {
            return Ok(None);
        };
        let mut v = original;
        while self.steps < self.budget {
            if self.delta_height(v).is_none() || self.numeric(v) {
                break;
            }
            self.steps += 1;
            let next = self.delta(v)?;
            if next == v {
                break;
            }
            v = next;
            if let Val::Proj(n, i, _) = self.node(v) {
                return Ok((n == name && i == index).then_some(v));
            }
        }
        Ok(None)
    }

    fn compare(&mut self, mut a: V, mut b: V) -> R<bool> {
        if self.steps >= 3072
            && self.budget == u64::MAX
            && self.top(a) == 0
            && self.top(b) == 0
            && matches!(
                (self.node(a), self.node(b)),
                (Val::Const(_, 0), Val::App(..))
                    | (Val::App(..), Val::Const(_, 0))
                    | (Val::Const(_, 0), Val::Const(_, 0))
            )
            && self.delta_height(a).is_some()
            && self.delta_height(b).is_some()
        {
            let t = self.known_type(a)?;
            if let Val::Const(k, _) = self.node(self.head(t)) {
                if self.structure(k).is_some()
                    && self.known_type(b)? == t
                    && self.separated(a, b)
                {
                    return Ok(false);
                }
            }
        }

        let mut proof_tested = false;
        let mut observed = false;
        let mut path_buf = [(0u32, 0u32); 32];
        let mut path_len = 0usize;

        loop {
            if a == b || path_buf[..path_len].iter().rev().any(|&(l, r)| l == b || r == a) {
                return Ok(true);
            }
            match (self.node(a), self.node(b)) {
                (Val::Sort(l), Val::Sort(r)) => return self.h.levels.eq(l, r),
                (Val::Pi(d, s), Val::Pi(e, t)) => return self.eq_binders(d, s, e, t, true),
                (Val::Lam(d, s), Val::Lam(e, t)) => return self.eq_binders(d, s, e, t, false),
                (Val::Small(i), Val::Small(j)) => return Ok(i == j),
                (Val::Big(i), Val::Big(j)) => return Ok(self.big(i) == self.big(j)),
                (Val::Str(i), Val::Str(j)) => {
                    return Ok(self.p.strings[i as usize] == self.p.strings[j as usize]);
                }
                (Val::App(f, ..), Val::App(g, ..))
                    if f == g
                        && matches!(self.node(f), Val::Const(k, 0) if k == self.prim.succ && k != 0)
                        && self.slice(a).len() == 1
                        && self.slice(b).len() == 1 =>
                {
                    a = self.slice(a)[0];
                    b = self.slice(b)[0];
                    proof_tested = false;
                    observed = false;
                    path_len = 0;
                    continue;
                }
                (Val::App(f, ..), Val::App(g, ..))
                    if f == g
                        && self.budget == u64::MAX
                        && matches!(self.node(f), Val::Const(k, _) if self.p.ind(k).is_some()) =>
                {
                    return self.eq_args(a, b);
                }
                (Val::App(..), Val::App(..))
                    if self.head(a) == self.head(b)
                        && !matches!(
                            self.node(self.head(a)),
                            Val::Lam(..) | Val::Let(..) | Val::Local(..)
                        )
                        && self.speculate(a, b, true)? == Some(true) =>
                {
                    return Ok(true);
                }
                (Val::Proj(n, i, x), Val::Proj(m, j, y))
                    if n == m && i == j && self.speculate(x, y, false)? == Some(true) =>
                {
                    return Ok(true);
                }
                _ => {}
            }

            if self.budget == u64::MAX {
                for &(l, r) in path_buf[..path_len].iter().rev() {
                    if l != a
                        && self.head(l) == self.head(b)
                        && matches!(self.node(b), Val::App(..))
                        && self.speculate(l, b, true)? == Some(true)
                    {
                        return Ok(true);
                    }
                    if r != b
                        && self.head(r) == self.head(a)
                        && matches!(self.node(a), Val::App(..))
                        && self.speculate(a, r, true)? == Some(true)
                    {
                        return Ok(true);
                    }
                }
            }
            if path_len < 32 {
                path_buf[path_len] = (a, b);
                path_len += 1;
            }

            if !observed && self.budget == u64::MAX {
                let candidate = |c: &Self, term: V, other: V| {
                    matches!(c.node(term), Val::App(..) | Val::Let(..) | Val::Proj(..))
                        && (c.top(term) == 0
                            || (c.numeric(term) && matches!(c.node(other), Val::Small(_))))
                };
                if self.is_scalar(a) && candidate(self, b, a) {
                    observed = true;
                    if let Some(v) = self.compute(b)? {
                        if v != b {
                            b = v;
                            continue;
                        }
                    }
                } else if self.is_scalar(b) && candidate(self, a, b) {
                    observed = true;
                    if let Some(v) = self.compute(a)? {
                        if v != a {
                            a = v;
                            continue;
                        }
                    }
                }
            }

            if !proof_tested
                && !matches!(
                    self.node(a),
                    Val::Sort(_) | Val::Pi(..) | Val::Small(_) | Val::Big(_) | Val::Str(_)
                )
                && !matches!(
                    self.node(b),
                    Val::Sort(_) | Val::Pi(..) | Val::Small(_) | Val::Big(_) | Val::Str(_)
                )
            {
                proof_tested = true;
                let t = self.known_type(a)?;
                if self.prop(t)? {
                    let s = self.known_type(b)?;
                    a = t;
                    b = s;
                    proof_tested = false;
                    observed = false;
                    path_len = 0;
                    continue;
                }
            }

            if (self.delta_height(a).is_some() && self.literal_eta(b, a)?)
                || (self.delta_height(b).is_some() && self.literal_eta(a, b)?)
            {
                return Ok(true);
            }

            if self.budget != u64::MAX {
                if let Some(v) = self.matching_projection(a, b)? {
                    b = v;
                    continue;
                }
                if let Some(v) = self.matching_projection(b, a)? {
                    a = v;
                    continue;
                }
            }

            let left = self.core(a)?;
            let right = self.core(b)?;
            if left != a || right != b {
                a = left;
                b = right;
                continue;
            }

            match (self.node(a), self.node(b)) {
                (Val::Lam(d, s), _) => return self.eta(d, s, b),
                (_, Val::Lam(d, s)) => return self.eta(d, s, a),
                _ => {}
            }

            let (ha, hb) = (self.delta_height(a), self.delta_height(b));
            let na = self.numeric(a);
            let nb = self.numeric(b);
            if (na || nb)
                && !observed
                && self.steps >= 3072
                && self.budget == u64::MAX
                && self.top(a) == 0
                && self.top(b) == 0
            {
                observed = true;
                if let Some(x) = self.compute(a)? {
                    if self.is_scalar(x) {
                        if let Some(y) = self.compute(b)? {
                            if self.is_scalar(y) {
                                a = x;
                                b = y;
                                continue;
                            }
                        }
                    }
                }
            }

            if na && !nb && hb.is_some() {
                b = self.delta(b)?;
                continue;
            }
            if nb && !na && ha.is_some() {
                a = self.delta(a)?;
                continue;
            }

            let closed = (na || nb) && self.top(a) == 0 && self.top(b) == 0;
            if na && closed && self.allow_reduce_nat(a, b) {
                if let Some(v) = self.reduce_nat(a)? {
                    if v != a {
                        a = v;
                        continue;
                    }
                }
            }
            if nb && closed && self.allow_reduce_nat(b, a) {
                if let Some(v) = self.reduce_nat(b)? {
                    if v != b {
                        b = v;
                        continue;
                    }
                }
            }

            if ha.is_none() && hb.is_none() && self.eq_args(a, b)? {
                return Ok(true);
            }
            if ha.is_some() || hb.is_some() {
                if ha >= hb {
                    a = self.delta(a)?;
                }
                if hb >= ha {
                    b = self.delta(b)?;
                }
                continue;
            }

            match (self.node(a), self.node(b)) {
                (Val::Small(_) | Val::Big(_) | Val::Str(_), _) => {
                    let x = self.expand_literal(a)?;
                    return if x == a {
                        Ok(false)
                    } else {
                        self.eq_args(x, b)
                    };
                }
                (_, Val::Small(_) | Val::Big(_) | Val::Str(_)) => {
                    let y = self.expand_literal(b)?;
                    return if y == b {
                        Ok(false)
                    } else {
                        self.eq_args(a, y)
                    };
                }
                _ => {}
            }

            if self.struct_eta(a, b)? || self.struct_eta(b, a)? {
                return Ok(true);
            }

            if !matches!(self.node(a), Val::Sort(_) | Val::Pi(..)) {
                let ty = self.known_type(a)?;
                let w = self.whnf(ty)?;
                if let Val::Const(n, _) = self.node(self.head(w)) {
                    if let Some((_, 0)) = self.structure(n) {
                        let t = self.known_type(b)?;
                        a = w;
                        b = t;
                        proof_tested = false;
                        observed = false;
                        path_len = 0;
                        continue;
                    }
                }
            }

            return Ok(false);
        }
    }

    fn eta(&mut self, domain: V, s: Scope, v: V) -> R<bool> {
        let ty = self.known_type(v)?;
        let ty = self.whnf(ty)?;
        let Val::Pi(d, _) = self.node(ty) else {
            return Ok(false);
        };
        if !self.eq(domain, d)? {
            return Ok(false);
        }
        let x = self.eigen(domain, merge(self.scope_top(s), self.top(v)));
        let a = self.inst(s, x)?;
        let b = self.app(v, x);
        self.eq(a, b)
    }

    fn literal_eta(&mut self, v: V, x: V) -> R<bool> {
        let Val::Const(n, _) = self.node(self.head(v)) else {
            return Ok(false);
        };
        let Some(c) = self.p.ctor(n) else {
            return Ok(false);
        };
        let owner = c.induct;
        if c.fields == 0
            || self.structure(owner).is_none()
            || self.slice(v).len() != (c.params + c.fields) as usize
        {
            return Ok(false);
        }
        for i in 0..c.fields {
            let field = self.slice(v)[(c.params + i) as usize];
            let r = if matches!(self.node(field), Val::Proj(..)) {
                field
            } else if self.slice(field).last() == Some(&x) {
                self.delta(field)?
            } else {
                return Ok(false);
            };
            if !matches!(self.node(r), Val::Proj(k, j, t) if k == owner && j == i && t == x) {
                return Ok(false);
            }
        }
        let t = self.known_type(v)?;
        let s = self.known_type(x)?;
        self.same_syntax(t, s)
    }

    fn struct_eta(&mut self, v: V, x: V) -> R<bool> {
        let Val::Const(n, _) = self.node(self.head(v)) else {
            return Ok(false);
        };
        let Some(c) = self.p.ctor(n) else {
            return Ok(false);
        };
        let owner = c.induct;
        if self.structure(owner).is_none() {
            return Ok(false);
        }
        let args = self.args(v);
        if args.len() != (c.params + c.fields) as usize {
            return Ok(false);
        }
        let t = self.known_type(v)?;
        let s = self.known_type(x)?;
        if !self.eq(t, s)? {
            return Ok(false);
        }
        for i in 0..c.fields {
            let p = self.v(Val::Proj(owner, i, x));
            if !self.eq(args[(c.params + i) as usize], p)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Heap-backed iterative definitional equality fallback for deep terms
    /// (`depth >= NATIVE_DEPTH_LIMIT`), guaranteeing O(1) OS stack on deep
    /// right-nested `App` chains (e.g. Church numerals), deep binders, and deep
    /// speculative congruence trials (e.g. `Nat.mul` / `BitVec` in `con-leche`).
    #[cold]
    fn eq_iter(&mut self, root_a: V, root_b: V) -> R<bool> {
        let saved_budget = self.budget;
        let saved_depth = self.depth;
        let res = self.with_depth_guard(|this| this.eq_iter_inner(root_a, root_b));
        if res.is_err() {
            self.budget = saved_budget;
            self.depth = saved_depth;
        }
        res
    }

    #[cold]
    fn eq_iter_inner(&mut self, root_a: V, root_b: V) -> R<bool> {
        let mut stack: Vec<EqFrame> = Vec::new();
        let mut drive = EqDrive::Pair(root_a, root_b);

        loop {
            let step_res = match drive {
                EqDrive::Pair(cur_a, cur_b) => self.eq_iter_pair(&mut stack, cur_a, cur_b),
                EqDrive::Compare(cur_a, cur_b) => self.eq_iter_compare(&mut stack, cur_a, cur_b, None),
                EqDrive::Resume(spec) => {
                    let a = spec.a;
                    let b = spec.b;
                    self.eq_iter_compare(&mut stack, a, b, Some(spec))
                }
                EqDrive::Deliver(res) => self.eq_iter_deliver(&mut stack, res),
                EqDrive::Done(res) => return Ok(res),
            };
            match step_res {
                Ok(next) => drive = next,
                Err(V2Error::BudgetExhausted) => {
                    let mut resumed = None;
                    while let Some(frame) = stack.pop() {
                        if let EqFrame::SpecResume(spec) = frame {
                            if spec.owns_budget {
                                self.budget = u64::MAX;
                                self.depth = spec.saved_depth;
                                self.steps = spec.saved_steps.saturating_add(256);
                                resumed = Some(spec);
                                break;
                            }
                        }
                    }
                    if let Some(spec) = resumed {
                        drive = EqDrive::Resume(spec);
                    } else {
                        return Err(V2Error::BudgetExhausted);
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    #[cold]
    fn eq_iter_pair(&mut self, stack: &mut Vec<EqFrame>, cur_a: V, cur_b: V) -> R<EqDrive> {
        if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
            return Err(self.semantic_depth_exceeded());
        }
        self.steps += 1;
        if self.steps >= self.budget {
            return Err(V2Error::BudgetExhausted);
        }
        if cur_a == cur_b {
            return Ok(EqDrive::Deliver(true));
        }
        let key = (cur_a.min(cur_b), cur_a.max(cur_b));
        if let Some(&cached) = self.h.equal.get(&key) {
            return Ok(EqDrive::Deliver(cached));
        }
        stack.push(EqFrame::Memo { key });
        if self.steps >= 3072
            && self.budget == u64::MAX
            && self.top(cur_a) == 0
            && self.top(cur_b) == 0
            && matches!(
                (self.node(cur_a), self.node(cur_b)),
                (Val::Const(_, 0), Val::App(..))
                    | (Val::App(..), Val::Const(_, 0))
                    | (Val::Const(_, 0), Val::Const(_, 0))
            )
            && self.delta_height(cur_a).is_some()
            && self.delta_height(cur_b).is_some()
        {
            let t = self.known_type(cur_a)?;
            if let Val::Const(k, _) = self.node(self.head(t)) {
                if self.structure(k).is_some()
                    && self.known_type(cur_b)? == t
                    && self.separated(cur_a, cur_b)
                {
                    return Ok(EqDrive::Deliver(false));
                }
            }
        }
        Ok(EqDrive::Compare(cur_a, cur_b))
    }

    #[cold]
    fn eq_iter_compare(
        &mut self,
        stack: &mut Vec<EqFrame>,
        mut a: V,
        mut b: V,
        resumed: Option<Box<SpecResume>>,
    ) -> R<EqDrive> {
        let (mut proof_tested, mut observed, mut path_buf, mut path_len, mut stage) =
            if let Some(state) = resumed {
                (
                    state.proof_tested,
                    state.observed,
                    state.path_buf,
                    state.path_len,
                    state.stage,
                )
            } else {
                (false, false, [(0u32, 0u32); 32], 0usize, SpecStage::Start)
            };

        loop {
            if matches!(stage, SpecStage::Start) {
                if a == b || path_buf[..path_len].iter().rev().any(|&(l, r)| l == b || r == a) {
                    return Ok(EqDrive::Deliver(true));
                }
                match (self.node(a), self.node(b)) {
                    (Val::Sort(l), Val::Sort(r)) => {
                        return Ok(EqDrive::Deliver(self.h.levels.eq(l, r)?));
                    }
                    (Val::Pi(d, s), Val::Pi(e, t)) | (Val::Lam(d, s), Val::Lam(e, t)) => {
                        stack.push(EqFrame::BinderDom { d, s, t });
                        return Ok(EqDrive::Pair(d, e));
                    }
                    (Val::Small(i), Val::Small(j)) => return Ok(EqDrive::Deliver(i == j)),
                    (Val::Big(i), Val::Big(j)) => {
                        return Ok(EqDrive::Deliver(self.big(i) == self.big(j)));
                    }
                    (Val::Str(i), Val::Str(j)) => {
                        return Ok(EqDrive::Deliver(
                            self.p.strings[i as usize] == self.p.strings[j as usize],
                        ));
                    }
                    (Val::App(f, ..), Val::App(g, ..))
                        if f == g
                            && matches!(self.node(f), Val::Const(k, 0) if k == self.prim.succ && k != 0)
                            && self.slice(a).len() == 1
                            && self.slice(b).len() == 1 =>
                    {
                        a = self.slice(a)[0];
                        b = self.slice(b)[0];
                        proof_tested = false;
                        observed = false;
                        path_len = 0;
                        stage = SpecStage::Start;
                        continue;
                    }
                    (Val::App(f, ..), Val::App(g, ..))
                        if f == g
                            && self.budget == u64::MAX
                            && matches!(self.node(f), Val::Const(k, _) if self.p.ind(k).is_some()) =>
                    {
                        let n = self.slice(a).len();
                        if n != self.slice(b).len() {
                            return Ok(EqDrive::Deliver(false));
                        }
                        stack.push(EqFrame::Args {
                            a,
                            b,
                            next_i: 0,
                            n,
                            fallthrough: None,
                        });
                        return Ok(EqDrive::Deliver(true));
                    }
                    (Val::App(..), Val::App(..))
                        if self.head(a) == self.head(b)
                            && !matches!(
                                self.node(self.head(a)),
                                Val::Lam(..) | Val::Let(..) | Val::Local(..)
                            )
                            && self.can_speculate_app(a, b) =>
                    {
                        let pairs = self.collect_ordered_diff_args(a, b);
                        if pairs.is_empty() {
                            return Ok(EqDrive::Deliver(true));
                        }
                        let owns_budget = self.budget == u64::MAX;
                        let saved_steps = self.steps;
                        let saved_depth = self.depth;
                        if owns_budget {
                            self.budget = self.steps.saturating_add(3072);
                        }
                        stack.push(EqFrame::SpecResume(Box::new(SpecResume {
                            a,
                            b,
                            proof_tested,
                            observed,
                            path_buf,
                            path_len,
                            stage: SpecStage::AfterDirectApp,
                            owns_budget,
                            saved_steps,
                            saved_depth,
                        })));
                        stack.push(EqFrame::SpecArgs { pairs });
                        return Ok(EqDrive::Deliver(true));
                    }
                    _ => {}
                }
                stage = SpecStage::AfterDirectApp;
            }

            if matches!(stage, SpecStage::AfterDirectApp) {
                if self.budget == u64::MAX {
                    if let (Val::Proj(n, i, x), Val::Proj(m, j, y)) = (self.node(a), self.node(b)) {
                        if n == m && i == j {
                            let saved_steps = self.steps;
                            let saved_depth = self.depth;
                            self.budget = self.steps.saturating_add(3072);
                            stack.push(EqFrame::SpecResume(Box::new(SpecResume {
                                a,
                                b,
                                proof_tested,
                                observed,
                                path_buf,
                                path_len,
                                stage: SpecStage::AfterDirectProj,
                                owns_budget: true,
                                saved_steps,
                                saved_depth,
                            })));
                            return Ok(EqDrive::Pair(x, y));
                        }
                    }
                }
                stage = SpecStage::AfterDirectProj;
            }

            if matches!(stage, SpecStage::AfterDirectProj) {
                stage = SpecStage::PathScan {
                    next_idx: path_len,
                    try_right: false,
                };
            }

            if let SpecStage::PathScan {
                mut next_idx,
                mut try_right,
            } = stage
            {
                if self.budget == u64::MAX {
                    while next_idx > 0 {
                        let (l, r) = path_buf[next_idx - 1];
                        if !try_right {
                            if l != a
                                && self.head(l) == self.head(b)
                                && matches!(self.node(b), Val::App(..))
                                && self.can_speculate_app(l, b)
                            {
                                let pairs = self.collect_ordered_diff_args(l, b);
                                if pairs.is_empty() {
                                    return Ok(EqDrive::Deliver(true));
                                }
                                let saved_steps = self.steps;
                                let saved_depth = self.depth;
                                self.budget = self.steps.saturating_add(3072);
                                stack.push(EqFrame::SpecResume(Box::new(SpecResume {
                                    a,
                                    b,
                                    proof_tested,
                                    observed,
                                    path_buf,
                                    path_len,
                                    stage: SpecStage::PathScan {
                                        next_idx,
                                        try_right: true,
                                    },
                                    owns_budget: true,
                                    saved_steps,
                                    saved_depth,
                                })));
                                stack.push(EqFrame::SpecArgs { pairs });
                                return Ok(EqDrive::Deliver(true));
                            }
                            try_right = true;
                        } else {
                            if r != b
                                && self.head(r) == self.head(a)
                                && matches!(self.node(a), Val::App(..))
                                && self.can_speculate_app(a, r)
                            {
                                let pairs = self.collect_ordered_diff_args(a, r);
                                if pairs.is_empty() {
                                    return Ok(EqDrive::Deliver(true));
                                }
                                let saved_steps = self.steps;
                                let saved_depth = self.depth;
                                self.budget = self.steps.saturating_add(3072);
                                stack.push(EqFrame::SpecResume(Box::new(SpecResume {
                                    a,
                                    b,
                                    proof_tested,
                                    observed,
                                    path_buf,
                                    path_len,
                                    stage: SpecStage::PathScan {
                                        next_idx: next_idx - 1,
                                        try_right: false,
                                    },
                                    owns_budget: true,
                                    saved_steps,
                                    saved_depth,
                                })));
                                stack.push(EqFrame::SpecArgs { pairs });
                                return Ok(EqDrive::Deliver(true));
                            }
                            next_idx -= 1;
                            try_right = false;
                        }
                    }
                }
            }

            if path_len < 32 {
                path_buf[path_len] = (a, b);
                path_len += 1;
            }
            if !observed && self.budget == u64::MAX {
                let candidate = |c: &Self, term: V, other: V| {
                    matches!(c.node(term), Val::App(..) | Val::Let(..) | Val::Proj(..))
                        && (c.top(term) == 0
                            || (c.numeric(term) && matches!(c.node(other), Val::Small(_))))
                };
                if self.is_scalar(a) && candidate(self, b, a) {
                    observed = true;
                    if let Some(v) = self.compute(b)? {
                        if v != b {
                            b = v;
                            stage = SpecStage::Start;
                            continue;
                        }
                    }
                } else if self.is_scalar(b) && candidate(self, a, b) {
                    observed = true;
                    if let Some(v) = self.compute(a)? {
                        if v != a {
                            a = v;
                            stage = SpecStage::Start;
                            continue;
                        }
                    }
                }
            }
            if !proof_tested
                && !matches!(
                    self.node(a),
                    Val::Sort(_) | Val::Pi(..) | Val::Small(_) | Val::Big(_) | Val::Str(_)
                )
                && !matches!(
                    self.node(b),
                    Val::Sort(_) | Val::Pi(..) | Val::Small(_) | Val::Big(_) | Val::Str(_)
                )
            {
                proof_tested = true;
                let ty_a = self.known_type(a)?;
                if self.prop(ty_a)? {
                    let ty_b = self.known_type(b)?;
                    a = ty_a;
                    b = ty_b;
                    proof_tested = false;
                    observed = false;
                    path_len = 0;
                    stage = SpecStage::Start;
                    continue;
                }
            }
            if (self.delta_height(a).is_some() && self.literal_eta(b, a)?)
                || (self.delta_height(b).is_some() && self.literal_eta(a, b)?)
            {
                return Ok(EqDrive::Deliver(true));
            }
            if self.budget != u64::MAX {
                if let Some(v) = self.matching_projection(a, b)? {
                    b = v;
                    stage = SpecStage::Start;
                    continue;
                }
                if let Some(v) = self.matching_projection(b, a)? {
                    a = v;
                    stage = SpecStage::Start;
                    continue;
                }
            }
            let left = self.core(a)?;
            let right = self.core(b)?;
            if left != a || right != b {
                a = left;
                b = right;
                stage = SpecStage::Start;
                continue;
            }
            match (self.node(a), self.node(b)) {
                (Val::Lam(domain, s), _) => {
                    let ty = self.known_type(b)?;
                    let ty = self.whnf(ty)?;
                    let Val::Pi(d, _) = self.node(ty) else {
                        return Ok(EqDrive::Deliver(false));
                    };
                    stack.push(EqFrame::EtaDom { domain, s, v: b });
                    return Ok(EqDrive::Pair(domain, d));
                }
                (_, Val::Lam(domain, s)) => {
                    let ty = self.known_type(a)?;
                    let ty = self.whnf(ty)?;
                    let Val::Pi(d, _) = self.node(ty) else {
                        return Ok(EqDrive::Deliver(false));
                    };
                    stack.push(EqFrame::EtaDom { domain, s, v: a });
                    return Ok(EqDrive::Pair(domain, d));
                }
                _ => {}
            }
            let (ha, hb) = (self.delta_height(a), self.delta_height(b));
            let na = self.numeric(a);
            let nb = self.numeric(b);
            if (na || nb)
                && !observed
                && self.steps >= 3072
                && self.budget == u64::MAX
                && self.top(a) == 0
                && self.top(b) == 0
            {
                observed = true;
                if let Some(x) = self.compute(a)? {
                    if self.is_scalar(x) {
                        if let Some(y) = self.compute(b)? {
                            if self.is_scalar(y) {
                                a = x;
                                b = y;
                                stage = SpecStage::Start;
                                continue;
                            }
                        }
                    }
                }
            }
            if na && !nb && hb.is_some() {
                b = self.delta(b)?;
                stage = SpecStage::Start;
                continue;
            }
            if nb && !na && ha.is_some() {
                a = self.delta(a)?;
                stage = SpecStage::Start;
                continue;
            }
            let closed = (na || nb) && self.top(a) == 0 && self.top(b) == 0;
            if na && closed && self.allow_reduce_nat(a, b) {
                if let Some(v) = self.reduce_nat(a)? {
                    if v != a {
                        a = v;
                        stage = SpecStage::Start;
                        continue;
                    }
                }
            }
            if nb && closed && self.allow_reduce_nat(b, a) {
                if let Some(v) = self.reduce_nat(b)? {
                    if v != b {
                        b = v;
                        stage = SpecStage::Start;
                        continue;
                    }
                }
            }
            if ha.is_some() || hb.is_some() {
                if ha >= hb {
                    a = self.delta(a)?;
                }
                if hb >= ha {
                    b = self.delta(b)?;
                }
                stage = SpecStage::Start;
                continue;
            }
            // Both non-delta: try `eq_args(a, b)` with fallthrough to literal/struct_eta/unit.
            let f = self.head(a);
            let g = self.head(b);
            let n = self.slice(a).len();
            let heads_can_match = if n != self.slice(b).len() {
                None
            } else if f == g {
                Some(None)
            } else {
                match (self.node(f), self.node(g)) {
                    (Val::Const(k, u), Val::Const(l, v))
                        if k == l && self.h.levels.same_args(u, v)? =>
                    {
                        Some(None)
                    }
                    (Val::Proj(k, i, x), Val::Proj(l, j, y)) if k == l && i == j => {
                        Some(Some((x, y)))
                    }
                    _ => None,
                }
            };
            if let Some(proj_head_pair) = heads_can_match {
                stack.push(EqFrame::Args {
                    a,
                    b,
                    next_i: 0,
                    n,
                    fallthrough: Some((a, b)),
                });
                if let Some((px, py)) = proj_head_pair {
                    return Ok(EqDrive::Pair(px, py));
                }
                return Ok(EqDrive::Deliver(true));
            }
            // Fall straight through to literal expansion / struct_eta / unit check.
            if let Some((na, nb)) = self.iter_post_args_fallback(a, b, stack)? {
                return Ok(EqDrive::Pair(na, nb));
            }
            return Ok(EqDrive::Deliver(false));
        }
    }

    #[cold]
    fn eq_iter_deliver(&mut self, stack: &mut Vec<EqFrame>, mut result: bool) -> R<EqDrive> {
        while let Some(frame) = stack.pop() {
            match frame {
                EqFrame::Memo { key } => {
                    self.h.equal.insert(key, result);
                }
                EqFrame::SpecResume(spec) => {
                    if spec.owns_budget {
                        let expired = self.steps >= self.budget;
                        self.budget = u64::MAX;
                        self.depth = spec.saved_depth;
                        if result && !expired {
                            result = true;
                            continue;
                        }
                        if expired {
                            self.steps = spec.saved_steps.saturating_add(256);
                        }
                        return Ok(EqDrive::Resume(spec));
                    }
                    if result {
                        continue;
                    }
                    return Ok(EqDrive::Resume(spec));
                }
                EqFrame::SpecArgs { mut pairs } => {
                    if !result {
                        continue;
                    }
                    while let Some((x, y)) = pairs.pop() {
                        if x == y || self.proof_argument(x)? {
                            continue;
                        }
                        stack.push(EqFrame::SpecArgs { pairs });
                        return Ok(EqDrive::Pair(x, y));
                    }
                    result = true;
                }
                EqFrame::Args {
                    a,
                    b,
                    mut next_i,
                    n,
                    fallthrough,
                } => {
                    if !result {
                        if let Some((fa, fb)) = fallthrough {
                            if let Some((na, nb)) = self.iter_post_args_fallback(fa, fb, stack)? {
                                return Ok(EqDrive::Pair(na, nb));
                            }
                        }
                        result = false;
                        continue;
                    }
                    while next_i < n {
                        let x = self.slice(a)[next_i];
                        let y = self.slice(b)[next_i];
                        next_i += 1;
                        if x == y || self.proof_argument(x)? {
                            continue;
                        }
                        stack.push(EqFrame::Args {
                            a,
                            b,
                            next_i,
                            n,
                            fallthrough,
                        });
                        return Ok(EqDrive::Pair(x, y));
                    }
                    result = true;
                }
                EqFrame::BinderDom { d, s, t } => {
                    if !result {
                        result = false;
                        continue;
                    }
                    let x = self.eigen(d, merge(self.scope_top(s), self.scope_top(t)));
                    let na = self.inst(s, x)?;
                    let nb = self.inst(t, x)?;
                    return Ok(EqDrive::Pair(na, nb));
                }
                EqFrame::EtaDom { domain, s, v } => {
                    if !result {
                        result = false;
                        continue;
                    }
                    let x = self.eigen(domain, merge(self.scope_top(s), self.top(v)));
                    let na = self.inst(s, x)?;
                    let nb = self.app(v, x);
                    return Ok(EqDrive::Pair(na, nb));
                }
                EqFrame::StructEtaFields {
                    owner,
                    params,
                    nfields,
                    next_i,
                    v,
                    x,
                    fallback_swap,
                } => {
                    if !result {
                        if let Some((sa, sb)) = fallback_swap {
                            stack.push(EqFrame::AfterStructEtaFirst { a: sa, b: sb });
                        }
                        result = false;
                        continue;
                    }
                    if next_i < nfields {
                        let arg_i = self.slice(v)[(params + next_i) as usize];
                        let proj_i = self.v(Val::Proj(owner, next_i, x));
                        stack.push(EqFrame::StructEtaFields {
                            owner,
                            params,
                            nfields,
                            next_i: next_i + 1,
                            v,
                            x,
                            fallback_swap,
                        });
                        return Ok(EqDrive::Pair(arg_i, proj_i));
                    }
                    result = true;
                }
                EqFrame::AfterStructEtaFirst { a, b } => {
                    if result {
                        continue;
                    }
                    if let Some((na, nb)) = self.iter_try_struct_eta(b, a, None, stack, true)? {
                        return Ok(EqDrive::Pair(na, nb));
                    }
                    if let Some((w, t)) = self.iter_unit_struct_pair(a, b)? {
                        return Ok(EqDrive::Pair(w, t));
                    }
                    result = false;
                }
                EqFrame::AfterStructEtaSecond { a, b } => {
                    if result {
                        continue;
                    }
                    if let Some((w, t)) = self.iter_unit_struct_pair(a, b)? {
                        return Ok(EqDrive::Pair(w, t));
                    }
                    result = false;
                }
            }
        }
        Ok(EqDrive::Done(result))
    }

    fn iter_post_args_fallback(
        &mut self,
        a: V,
        b: V,
        stack: &mut Vec<EqFrame>,
    ) -> R<Option<(V, V)>> {
        match (self.node(a), self.node(b)) {
            (Val::Small(_) | Val::Big(_) | Val::Str(_), _) => {
                let x = self.expand_literal(a)?;
                if x == a {
                    return Ok(None);
                }
                return self.iter_push_strict_eq_args(x, b, stack);
            }
            (_, Val::Small(_) | Val::Big(_) | Val::Str(_)) => {
                let y = self.expand_literal(b)?;
                if y == b {
                    return Ok(None);
                }
                return self.iter_push_strict_eq_args(a, y, stack);
            }
            _ => {}
        }
        if let Some(pair) = self.iter_try_struct_eta(a, b, Some((a, b)), stack, false)? {
            return Ok(Some(pair));
        }
        if let Some(pair) = self.iter_try_struct_eta(b, a, None, stack, true)? {
            return Ok(Some(pair));
        }
        self.iter_unit_struct_pair(a, b)
    }

    fn iter_push_strict_eq_args(
        &mut self,
        a: V,
        b: V,
        stack: &mut Vec<EqFrame>,
    ) -> R<Option<(V, V)>> {
        let f = self.head(a);
        let g = self.head(b);
        let n = self.slice(a).len();
        if n != self.slice(b).len() {
            return Ok(None);
        }
        if f != g {
            match (self.node(f), self.node(g)) {
                (Val::Const(k, u), Val::Const(l, v))
                    if k == l && self.h.levels.same_args(u, v)? => {}
                (Val::Proj(k, i, x), Val::Proj(l, j, y)) if k == l && i == j => {
                    stack.push(EqFrame::Args {
                        a,
                        b,
                        next_i: 0,
                        n,
                        fallthrough: None,
                    });
                    return Ok(Some((x, y)));
                }
                _ => return Ok(None),
            }
        }
        for i in 0..n {
            let x = self.slice(a)[i];
            let y = self.slice(b)[i];
            if x == y || self.proof_argument(x)? {
                continue;
            }
            stack.push(EqFrame::Args {
                a,
                b,
                next_i: i + 1,
                n,
                fallthrough: None,
            });
            return Ok(Some((x, y)));
        }
        // All arguments already matched: push a trivially-true self-pair so caller sees `true`.
        Ok(Some((a, a)))
    }

    fn iter_try_struct_eta(
        &mut self,
        v: V,
        x: V,
        first_fallback: Option<(V, V)>,
        stack: &mut Vec<EqFrame>,
        is_second: bool,
    ) -> R<Option<(V, V)>> {
        let Val::Const(n, _) = self.node(self.head(v)) else {
            return Ok(None);
        };
        let Some(c) = self.p.ctor(n) else {
            return Ok(None);
        };
        let owner = c.induct;
        if self.structure(owner).is_none() || self.slice(v).len() != (c.params + c.fields) as usize
        {
            return Ok(None);
        }
        let t = self.known_type(v)?;
        let s = self.known_type(x)?;
        if is_second {
            stack.push(EqFrame::AfterStructEtaSecond { a: x, b: v });
        }
        stack.push(EqFrame::StructEtaFields {
            owner,
            params: c.params,
            nfields: c.fields,
            next_i: 0,
            v,
            x,
            fallback_swap: first_fallback,
        });
        Ok(Some((t, s)))
    }

    fn iter_unit_struct_pair(&mut self, a: V, b: V) -> R<Option<(V, V)>> {
        if matches!(self.node(a), Val::Sort(_) | Val::Pi(..)) {
            return Ok(None);
        }
        let ty = self.known_type(a)?;
        let w = self.whnf(ty)?;
        if let Val::Const(n, _) = self.node(self.head(w)) {
            if let Some((_, 0)) = self.structure(n) {
                let t = self.known_type(b)?;
                return Ok(Some((w, t)));
            }
        }
        Ok(None)
    }
}

#[derive(Clone, Copy)]
enum SpecStage {
    Start,
    AfterDirectApp,
    AfterDirectProj,
    PathScan { next_idx: usize, try_right: bool },
}

struct SpecResume {
    a: V,
    b: V,
    proof_tested: bool,
    observed: bool,
    path_buf: [(V, V); 32],
    path_len: usize,
    stage: SpecStage,
    owns_budget: bool,
    saved_steps: u64,
    saved_depth: u32,
}

enum EqDrive {
    Pair(V, V),
    Compare(V, V),
    Resume(Box<SpecResume>),
    Deliver(bool),
    Done(bool),
}

enum EqFrame {
    Memo {
        key: (V, V),
    },
    SpecResume(Box<SpecResume>),
    SpecArgs {
        pairs: Vec<(V, V)>,
    },
    Args {
        a: V,
        b: V,
        next_i: usize,
        n: usize,
        fallthrough: Option<(V, V)>,
    },
    BinderDom {
        d: V,
        s: Scope,
        t: Scope,
    },
    EtaDom {
        domain: V,
        s: Scope,
        v: V,
    },
    StructEtaFields {
        owner: super::source::Name,
        params: u32,
        nfields: u32,
        next_i: u32,
        v: V,
        x: V,
        fallback_swap: Option<(V, V)>,
    },
    AfterStructEtaFirst {
        a: V,
        b: V,
    },
    AfterStructEtaSecond {
        a: V,
        b: V,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::GlobalArena;
    use crate::compute::SharedNaturals;
    use crate::nat::Primitives;
    use crate::source::OwnedProgram;
    use crate::CheckPolicy;
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, InductiveInfo, LevelId, LevelNode, NameId, RecursorInfo,
        RecursorRule,
    };

    fn mk_wrap_arena() -> (GlobalArena, NameId, NameId, NameId, NameId, NameId, NameId) {
        let mut a = GlobalArena::new();
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(nu));
        let su = a.intern_sort(lu);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let nw = a.intern_name_str(NameId::ANONYMOUS, "Wrap");
        let nmk = a.intern_name_str(nw, "mk");
        let nrec = a.intern_name_str(nw, "rec");
        let cw = a.intern_const(nw, &[]);
        let cmk = a.intern_const(nmk, &[]);
        let ind_ty = a.intern_forall(nx, type0, type0, BinderInfo::Default);
        let w_b1 = a.intern_app(cw, b1);
        let mk_ty = {
            let t = a.intern_forall(nx, b0, w_b1, BinderInfo::Default);
            a.intern_forall(nx, type0, t, BinderInfo::Default)
        };
        let w_b0 = a.intern_app(cw, b0);
        let mot_ty = a.intern_forall(nx, w_b0, su, BinderInfo::Default);
        let mk_b2_b0 = {
            let t = a.intern_app(cmk, b2);
            a.intern_app(t, b0)
        };
        let min_ret = a.intern_app(b1, mk_b2_b0);
        let min_ty = a.intern_forall(nx, b1, min_ret, BinderInfo::Default);
        let w_b2 = a.intern_app(cw, b2);
        let rec_ret = a.intern_app(b2, b0);
        let rec_ty = {
            let t = a.intern_forall(nx, w_b2, rec_ret, BinderInfo::Default);
            let t = a.intern_forall(nx, min_ty, t, BinderInfo::Default);
            let t = a.intern_forall(nx, mot_ty, t, BinderInfo::Default);
            a.intern_forall(nx, type0, t, BinderInfo::Default)
        };
        let rhs_body = a.intern_app(b1, b0);
        let rhs = {
            let t = a.intern_lam(nx, b2, rhs_body, BinderInfo::Default);
            let t = a.intern_lam(nx, min_ty, t, BinderInfo::Default);
            let t = a.intern_lam(nx, mot_ty, t, BinderInfo::Default);
            a.intern_lam(nx, type0, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nw,
                level_params: Box::new([]),
                ty: ind_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([nw]),
                ctors: Box::new([nmk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nmk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: nw,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: nrec,
                level_params: Box::new([nu]),
                ty: rec_ty,
                all: Box::new([nw]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule { ctor: nmk, nfields: 1, rhs }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let na = a.intern_name_str(NameId::ANONYMOUS, "A");
        let nb = a.intern_name_str(NameId::ANONYMOUS, "B");
        let nwa = a.intern_name_str(NameId::ANONYMOUS, "wa");
        let nwb = a.intern_name_str(NameId::ANONYMOUS, "wb");
        let ea = a.intern_const(na, &[]);
        let eb = a.intern_const(nb, &[]);
        let ty_wa = a.intern_app(cw, ea);
        let ty_wb = a.intern_app(cw, eb);
        a.push_decl(Decl::Axiom { name: na, level_params: Box::new([]), ty: type0, is_unsafe: false });
        a.push_decl(Decl::Axiom { name: nb, level_params: Box::new([]), ty: type0, is_unsafe: false });
        a.push_decl(Decl::Axiom { name: nwa, level_params: Box::new([]), ty: ty_wa, is_unsafe: false });
        a.push_decl(Decl::Axiom { name: nwb, level_params: Box::new([]), ty: ty_wb, is_unsafe: false });
        a.finalize_readonly();
        (a, nw, nmk, na, nb, nwa, nwb)
    }

    #[test]
    fn struct_eta_accepts_same_type() {
        let (a, nw, nmk, na, _nb, nwa, _nwb) = mk_wrap_arena();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;
        let vmk = c.v(Val::Const(nmk.0, 0));
        let va = c.v(Val::Const(na.0, 0));
        let vwa = c.v(Val::Const(nwa.0, 0));
        let p0 = c.v(Val::Proj(nw.0, 0, vwa));
        let reconstructed = c.apps(vmk, &[va, p0]);
        assert!(c.struct_eta(reconstructed, vwa).unwrap());
    }

    #[test]
    fn struct_eta_rejects_mismatched_types() {
        let (a, nw, nmk, na, _nb, _nwa, nwb) = mk_wrap_arena();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;
        let vmk = c.v(Val::Const(nmk.0, 0));
        let va = c.v(Val::Const(na.0, 0));
        let vwb = c.v(Val::Const(nwb.0, 0));
        let p0 = c.v(Val::Proj(nw.0, 0, vwb));
        // `Wrap.mk A (Wrap.0 wb)` has type `Wrap A`, while `wb` has type `Wrap B`.
        let mismatched = c.apps(vmk, &[va, p0]);
        assert!(
            !c.struct_eta(mismatched, vwb).unwrap(),
            "struct_eta must reject mismatched structure types"
        );
    }

    #[test]
    fn same_syntax_accepts_equal_const_levels() {
        let mut a = GlobalArena::new();
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let nfoo = a.intern_name_str(NameId::ANONYMOUS, "Foo");
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        let u = c.h.levels.param(nu.0);
        let u0 = c.h.levels.max(u, 0);
        let l1 = c.h.levels.lists.intern(&[u]);
        let l2 = c.h.levels.lists.intern(&[u0]);
        let c1 = c.v(Val::Const(nfoo.0, l1));
        let c2 = c.v(Val::Const(nfoo.0, l2));
        assert!(c.same_syntax(c1, c2).unwrap());
    }

    #[test]
    fn same_syntax_rejects_mismatched_const_levels() {
        let mut a = GlobalArena::new();
        let nfoo = a.intern_name_str(NameId::ANONYMOUS, "Foo");
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        let zero = 0;
        let one = c.h.levels.succ(0);
        let l0 = c.h.levels.lists.intern(&[zero]);
        let l1 = c.h.levels.lists.intern(&[one]);
        let c0 = c.v(Val::Const(nfoo.0, l0));
        let c1 = c.v(Val::Const(nfoo.0, l1));
        assert!(
            !c.same_syntax(c0, c1).unwrap(),
            "same_syntax must reject Val::Const with distinct universe arguments"
        );
    }
}
