# Lean 4 归纳类型、Recursor、Projection 与 Quotient 内核校验规格书 (`INDUCTIVE_DESIGN_SPEC.md`)

> **项目与版本说明**：本项目现名 **`Sieve`**（原 `fast-lean-kernel`）；本文档基于 v1 考古整理，仅供参考，如有差异以 v2 源码与 `docs/ARCHITECTURE_AND_METHODS.md` 为准。
> **作者**：Track A / Role-3（归纳类型 & 声明总检工程师 `inductive-spec`）
> **状态**：Task-3.1 冻结规范（对接官方 `lean4/src/kernel/{inductive,type_checker,quot}.cpp` 与 `lean4lean`）
> **安全红线**：**宁严勿松，健全性第一（`98/98 bad` 0 误放行 + `140/140 good` 0 误拒收）**

---

## 0. 核心安全原则：零信任导出模型 (Zero-Trust Export Model)

`lean4export` v3.1.0 NDJSON 中的 `{"inductive": {"types": [...], "ctors": [...], "recs": [...]}}` 与 `{"quot": {...}}` **携带大量由导出端填写的派生元数据**（`all`、`isRec`、`isReflexive`、`numNested`、`numIndices`、`ctor.numFields`、`ctor.cidx`、`rec.k`、`rec.numMotives`、`rec.numMinors`、`rec.type`、`rule.nfields`、`rule.rhs`）。

在恶意对抗输入（`bad/bugs/*`、`bad/other/*`、`bad/tutorial/*`）中，攻击者可以直接篡改上述任意字段以绕过正性检查、伪造大消去、欺骗 Structure-$\eta$、注入非法 `RecursorRule.rhs` 或劫持嵌套递归子。因此本内核强制执行**零信任原则**：

1. **原子块校验**：每个 `{"inductive": {types, ctors, recs}}` 必须作为一个**不可拆分的原子块**进入校验（参见第 9 节对 `src/types.rs` 的接口提案），绝不可拆成孤立的 `Inductive`/`Constructor`/`Recursor` 声明后丢失块归属关系。
2. **独立推导 + 严格核对**：所有派生属性（`num_indices`、`num_fields`、`is_rec`、`is_reflexive`、`num_nested`、`can_elim_to_type`、`is_k`、完整 `RecursorInfo` 集合与 `RecursorRule`）必须**由内核仅从 `(types.ty, ctors.ty, num_params, level_params)` 独立推导/合成**，再与导出字段逐一比对；任何偏差一律返回 `KernelOutcome::Rejected`（`exit 1`）。
3. **禁止含 Proof Irrelevance 的 DefEq 核对 Recursor**：对导出 `RecursorInfo.ty` 与 `RecursorRule.rhs` 的核对，**严禁**仅依赖启用 Proof Irrelevance 的 `is_def_eq`，必须执行**严格结构 $\alpha$-等价**（去 `MData`、忽略 binder 名与 `BinderInfo`，零 $\beta/\zeta/\delta$/proof-irrel 转换）。

---

## 1. 声明总检、`all` 一致性防伪造与命名空间唯一性

对任意归纳块 `B = (types, ctors, recs)`，在进入类型与正性校验前必须通过以下结构与命名不变量：

### 1.1 `types` 与 `all` 一致性（封堵伪造/分裂互递归攻击）
1. `types` 必须非空（`!types.is_empty()`）。
2. 令 `block_names = [t.name for t in types]`：
   - 每个 `t.name` 必须**尚未在环境中声明**（拦截 `133_dup_ind_def`）；
   - `block_names` 内部不得有重复名称。
3. **铁律（`all` 严格相等）**：
   - 对块内每个 `t ∈ types`，必须严格满足 `t.all == block_names`（顺序与集合完全一致！）；
   - 对块内每个 `r ∈ recs`，必须严格满足 `r.all == block_names`。
   - **安全意义**：
     - 防止攻击者在后续块伪造 `all = ["False", "Fake"]` 冒充为已声明类型 `False` 添加构造子（拦截 `bad/bugs/inductive-forged-all.ndjson`）；
     - 防止攻击者在互递归块 `[A, B]` 中把 `A.all = ["A"]`、`B.all = ["B"]` 拆开，以逃避互递归负位置检测（拦截 `bad/bugs/inductive-split-all.ndjson`）；
     - 防止孤立 recursor 声明 `all = []` 或错误 `all`（拦截 `bad/bugs/orphan-rec.ndjson`）。
4. 无论导出 `t.all` 为何值，正性检查始终以 `block_names` 作为互递归集合 `I_set`。

### 1.2 宇宙参数唯一性与闭合性
1. 对每个 `t ∈ types`，`t.level_params` 中不得出现重复 `NameId`（拦截 `bad/tutorial/048_inductLevelParam.ndjson`）。
2. 同一互递归块内，所有 `t ∈ types` 必须具有**完全一致的 `level_params` 列表**与**完全一致的 `num_params`**。
3. 对每个 `c ∈ ctors`，`c.level_params` 必须等于其所属归纳类型的 `level_params`，且 `c.num_params == ind.num_params`。
4. **宇宙参数闭合性检查**：遍历 `t.ty`、`c.ty`、`r.ty` 以及每条 `rule.rhs` 中的每一个 `Sort(l)` 与 `Const(_, ls)`，其中出现的任意 `LevelNode::Param(p)` 必须属于该声明自身的 `level_params`（拦截 `bad/other/inductive-undeclared-universe.ndjson`）。

### 1.3 构造子与递归子名称唯一性及归属校验
1. 块内所有声明名集合 `names(types) ∪ names(ctors) ∪ names(recs)` 必须：
   - 两两互不相同（拦截 `138_dup_ctor_rec`、`139_DupConCon`）；
   - 全部**尚未在环境中存在**（拦截 `133_dup_ind_def`、`134_dup_ctor_def`、`135_dup_rec_def`、`137_dup_rec_def2`、`nested-rec-hijack`）。
2. 对每个 `c ∈ ctors`：
   - `c.indep_ind` 必须存在于 `block_names` 中（拦截 `bad/other/orphan-ctor.ndjson`）；
   - 按 `c.indep_ind` 分组后，每个归纳类型 `t` 的构造子序列必须与 `t.ctors` 完全一致，且每个构造子的 `c.cidx` 必须严格等于其在 `t.ctors` 中的 0-based 下标。
3. `recs` 集合必须与内核合成的精确 recursor 列表（`{I.rec | I ∈ types} ∪ {I_0.rec_1 .. I_0.rec_{num_nested}}`）一一对应，不多不少、不改名（拦截 `bad/other/extra-rec.ndjson`、`bad/bugs/orphan-rec.ndjson`、`bad/tutorial/073_BogusRecursor.ndjson`、`bad/tutorial/136_misnamed_rec_user.ndjson`、`bad/bugs/nested-rec-hijack.ndjson`）。

### 1.4 `unsafe` / `partial` 与 `Declined (exit 2)` 契约
- `Decl::Axiom { is_unsafe: true, .. }`、`Decl::Definition { safety: Unsafe | Partial, .. }`、`Decl::Opaque { is_unsafe: true, .. }`、`InductiveInfo { is_unsafe: true, .. }`，以及已知不健全编译信任公理（`Lean.ofReduceBool`、`Lean.trustCompiler`）：
  - **注意区分 `bad/tutorial/140_falseFromUnsafe.ndjson` 与 `bad/tutorial/141_falseFromPartial.ndjson`**：
    - 在 Lean Kernel Arena 规范中，若文件中包含 `unsafe` / `partial` 声明但被普通 `safe` 定理引用或试图在 safe 模式下证明 `False`，需核对官方 `leanchecker` 行为：`leanchecker` 默认在 safe 模式下**拒绝（Rejected, exit 1）**包含 `unsafe` 依赖或非法 `partial` 的声明（`140`/`141` 在 `bad/tutorial/` 中预期为 `Rejected` exit 1！），仅对未实现内核特性或显式不支持的编译器公理返回 `Declined`（exit 2）。具体 `decl.rs` 判定策略在 M1 集成时与 4 号核实 `140`/`141` 原始载荷后固化。

---

## 2. 归纳类型签名、参数/索引与宇宙层级约束

### 2.1 归纳类型自身合法性 (`check_inductive_types`)
在空局部上下文 `Γ = ∅` 下，对块内每个 `I ∈ types`：
1. 推导 `infer_type(I.ty)` 经 `whnf` 后必须是 `Sort(_)`（即 `I.ty` 本身是一个合法类型）。
2. 沿 `I.ty` 逐层调用 `whnf` 剥离 `ForallE` 绑定：
   - 先剥离前 `num_params` 个参数 `(p_0 : P_0) ... (p_{n-1} : P_{n-1})`。若绑定不足 `num_params` 个，立即拒绝（拦截 `bad/tutorial/049_inductTooFewParams.ndjson`）。
   - 若块内包含多个互递归类型，所有 `I_k` 的前 `num_params` 个参数类型必须逐一 `is_def_eq`（在相同的参数局部上下文中）。
   - 继续调用 `whnf` 剥离剩余所有 `ForallE` 绑定作为索引 `(i_0 : IDX_0) ... (i_{m-1} : IDX_{m-1})`，计数得到真实 `computed_num_indices`；必须严格满足 `computed_num_indices == I.num_indices`。
3. **最终返回类型必须经 `whnf` 归约为 `Expr::Sort(ind_level)`**：
   - 若 `whnf(body)` 不是 `Expr::Sort(l)`（例如函数常量 `constType`、公理 `aType`、或依赖自由参数而卡住的 `Gate.rec ... h`），**立即拒绝**（拦截 `046_inductBadNonSort`、`047_inductBadNonSort2`、`proj-of-stuck-prop` 中的卡死 `resultSort`）。
   - 记录 `I` 的真实结果宇宙 `result_level = l`（后续大消去、`is_k`、宇宙约束与 `.proj` 全部使用该规范化后的 `result_level`）。
   - 若块内有多个互递归类型，要求所有 `I_k` 具有相同的 `is_zero(result_level)` / 兼容结果宇宙（精确遵循 `lean4/src/kernel/inductive.cpp`：同一互递归块内所有 `I_k` 的 `result_level` 必须 `level::is_equiv` 相等！）。

### 2.2 宇宙层级约束 (`check_universe_constraints`)
对于 `I` 的每个构造子 `c` 的每一个字段 `(f_j : A_j)`：
1. 在包含参数与前置字段的局部上下文中推导 `infer_type(A_j)`，经 `whnf` 得 `Sort(u_j)`。
2. 若 `!level_is_zero(I.result_level)`（即 `I` **不是**严格 `Prop`）：
   - 必须满足 **`level::is_leq(u_j, I.result_level)`**！
   - 若违反，立即返回 `UniverseConstraintViolation`（拦截 `bad/tutorial/061_typeWithTooHighTypeField.mk.ndjson`：`Type 0` 归纳类型不能携带 `x : Type 0`（其类型为 `Sort 2`）字段）。
   - **重要边界**：当 `I.result_level = Param(u)` 时，`level_is_zero(Param(u))` 为 `false`！因此 `Sort u` 归纳类型**不具备阻抗性**，其字段宇宙 `u_j` 必须满足 `u_j ≤ u`（例如不能携带 `Bool : Type 0` 因为 `1 ≤ u` 在 `u = 0` 时不成立；只能携带类型宇宙为 `0` 或 `≤ u` 的字段）。
3. 当 `level_is_zero(I.result_level)` 为 `true`（严格 `Prop`，含 `Zero` 及 `IMax(a, Zero)`）时：
   - 由 `Prop` 的阻抗性（Impredicativity），允许字段拥有任意宇宙 `u_j`（例如 `Exists`、`PropStructure`、`Eq`）。

---

## 3. 构造子形态与 Mutual 严格正性检查 (Strict Positivity)

> 本节精准对齐 `lean4/src/kernel/inductive.cpp::check_intro_rules` 与 `check_positivity`，并由真实用例 `good/055`、`bad/056`、`bad/057`、`good/119`、`good/120` 逐条交叉实证。

### 3.1 构造子整体形态校验 (`check_ctor_shape`)
在**将本块全部 `types` 以临时常量形式注册进环境后**，对每个构造子 `c`（所属 `I = c.indep_ind`）：
1. **完整类型检查原始 `c.ty`**（**关键**：必须在任何 Nested Inductive 展开替换之前执行！）：
   - 检查 `infer_type(c.ty)` 经 `whnf` 为 `Sort(_)`。
   - **安全意义**：若构造子字段中出现 `L (E w) ((w.C#0).C#0)` 且 `L` 的第二个参数在 `L.mk` 中未被使用，先完整类型检查原始 `c.ty` 将立即在 `((w.C#0).C#0)` 处报错，**彻底封堵 `bad/bugs/nested-unused-param.ndjson`**！
2. **按语法 `ForallE` 剥离构造子望远镜（严禁对构造子外层结果做 `whnf`！）**：
   - 先按语法 `ForallE` 剥离 `num_params` 个参数绑定：
     - 每个参数的类型允许通过 `is_def_eq` 与 `I` 对应的参数类型等价（允许 `good/055_reduceCtorParam`、`119`、`120` 中参数写成 `id (Sort 2) (Sort 1)`，同时拒绝 `bad/050_inductWrongCtorParams` 中参数类型不等价！）。
   - 继续按语法 `ForallE` 剥离所有字段绑定 `(f_0 : A_0) ... (f_{k-1} : A_{k-1})`：
     - 若外层是可归约应用（如 `id (Sort 1) I`），因为不做外层 `whnf`，立即在返回类型头检查失败（拦截 `bad/tutorial/056_reduceCtorType.mk.ndjson`！）。
     - 计数得到真实字段数 `k`，必须严格满足 **`k == c.num_fields`**（拦截 `bad/bugs/ctor-num-fields.ndjson` 中 1 字段伪造 `numFields = 0` 破坏 Structure-$\eta$！）。
3. **校验构造子返回类型 `ret`**（语法检查，不做 `whnf`）：
   - 将 `ret`（去 `MData`）拆分为应用脊柱 `head arg_0 ... arg_{p+m-1}`：
   - `head` 必须是 `Const(h, ls)`，且 **`h == c.indep_ind`**（严格等于该构造子所属的单个归纳类型，而非任意 `∈ all`！拦截 `bad/bugs/inductive-forged-all.ndjson`）；
   - `ls` 必须按序严格等于 `[Level::Param(u) for u in I.level_params]`（拦截 `bad/tutorial/052_inductWrongCtorResLevel.ndjson` 中 `{u2, u1}` 颠倒）；
   - 总实参数必须等于 `I.num_params + I.num_indices`；
   - 前 `num_params` 个实参必须严格是对应的参数变量 `p_0, ..., p_{n-1}`（拦截 `bad/tutorial/051_inductWrongCtorResParams.ndjson` 中参数顺序颠倒 `I y x`）；
   - 后 `num_indices` 个索引实参 `idx_0, ..., idx_{m-1}` 中，**任意 `idx_r` 语法上均不得包含 `I_set` 中任何归纳类型**（拦截 `bad/tutorial/053_inductInIndex.ndjson`）。

### 3.2 严格正性判定算法 (`check_positivity`)
对构造子的每个字段类型 `arg_ty`（处于局部上下文中，含参数 `p_0..p_{n-1}` 与前置字段 `f_0..f_{j-1}`）：

```text
check_positivity(arg_ty, I_set, under_forall = false):
  1. t := strip_mdata(whnf(arg_ty))
     // 注意：对字段类型自身（以及 Pi body）做 whnf，允许 good/055、119、120
     // 中 `constType (I α) ...` 归约暴露正位置的 `I α`！
  2. if !has_const_occ_syntactic(t, I_set):
       return NonRecursive
  3. if t is ForallE(dom, body):
       // 【铁律】严禁对 dom 做 whnf！直接语法扫描！
       // 拦截 bad/054_indNeg, bad/057_indNegReducible, bad/117_reflOccLeft, bad/inductive-split-all!
       if has_const_occ_syntactic(dom, I_set):
         return Err(NegativeOccurrence)
       // 扩展局部上下文，递归检查 body，并标记 under_forall = true (reflexive 候选)
       return check_positivity(body, I_set, under_forall = true)
  4. if is_valid_ind_app(t, I_set, params, level_params):
       // 头 ∈ I_set；宇宙实参严格等于 level_params；
       // 前 num_params 个实参严格为 p_0..p_{n-1}；
       // 后 num_indices 个索引实参语法不含 I_set（拦截 bad/118_reflOccInIndex！）
       return Recursive { reflexive: under_forall }
  5. if is_valid_nested_ind_app(t, I_set, params, level_params):
       // 见第 4 节 Nested Inductive 校验与展开！
       return NestedRecursive { outer_ind, ..., reflexive: under_forall }
  6. otherwise:
       // 例如 stuck recursor `Gate.rec ... Owner ... h`（拦截 bad/bugs/rec-missing-ih!）
       // 或作为其他非归纳函数/公理的参数 `F I`
       return Err(NonPositiveOccurrence)
```

### 3.3 `is_rec` 与 `is_reflexive` 推导
- `computed_is_rec`：同一互递归块中，任意构造子的任意字段为 `Recursive` 或 `NestedRecursive` 即为 `true`（Lean 4 中互递归块共享 `is_rec`，若单类型无递归字段则为 `false`）。
- `computed_is_reflexive`：当且仅当存在某个递归字段（含展开后的 nested 构造子字段！参见 `bad/bugs/nested-name-capture.ndjson` 中的 `Shadow`，其字段为 `Cov Shadow`，展开后 `Cov.mk : (U → Shadow) → Cov Shadow` 在 `∀` 下递归，故 `Shadow.isReflexive = true`！）具有 `reflexive == true`（即递归出现位于至少一个 `ForallE` 绑定体下方）。
- 导出值 `ind.is_rec`、`ind.is_reflexive`、`ind.num_nested` 必须与内核推导值严格一致。

---

## 4. Nested Inductive 展开、正性验证与防劫持规则

当构造子字段经 `whnf`（并剥离不含 `I_set` 的外层 `∀`）出现形如 `J.{ls} q_0 ... q_{m-1} idx_0 ... idx_{s-1}` 的嵌套应用时：

### 4.1 嵌套合法性前提
1. `J` 必须是环境中**已经校验通过的外部归纳类型**（`J ∉ I_set`），且若当前块为 safe，则 `!J.is_unsafe`。
2. `ls.len() == J.level_params.len()`，且 `outer_args.len() == J.num_params + J.num_indices`。
3. `I_set` 必须至少出现在某个**参数实参** `q_a`（`0 ≤ a < J.num_params`）中，且**绝对不得出现在任何索引实参** `idx_b`（`J.num_params ≤ b < outer_args.len()`）中！
4. **参数无局部依赖约束**：每个嵌套参数实参 `q_a`（`0 ≤ a < J.num_params`）中，除当前归纳块的外层参数 `p_0 .. p_{p-1}` 之外，**不得依赖任何局部绑定变量**（包括前置字段、索引或字段内层 `∀` 变量）。
5. **原始类型已先完成全量类型检查**（第 3.1.1 节），确保 `q_a` 中即使在 `J` 的构造子里未使用的参数也已完整通过类型检查（封堵 `bad/bugs/nested-unused-param.ndjson`）。

### 4.2 辅助互递归块展开 (`replace_nested_rec`)
1. 按出现顺序去重（参数序列与宇宙实参等价视为同一个嵌套实例），为每个嵌套实例 `(J, ls, q_0..q_{m-1})` 分配内部临时辅助归纳名 `_aux_nested_k`（`k = 1, 2, ...`），计数最终得到 `computed_num_nested`。
2. 将 `J` 的类型与全部构造子按 `J.level_params ↦ ls`、`J.params ↦ q_0..q_{m-1}` 实例化，并在新构造子字段中**递归执行嵌套替换**（例如 `Lean.Syntax` 嵌套 `Array Lean.Syntax`，而 `Array.mk : List α → Array α` 又引入第二个嵌套实例 `List Lean.Syntax`，自动得到 `numNested = 2` 与 `Lean.Syntax.rec_1`、`Lean.Syntax.rec_2`！）。
3. 将所有 `_aux_nested_k` 并入扩展互递归块 `I_ext = I_set ∪ {_aux_nested_1, ..., _aux_nested_r}`，对 `I_ext` 执行**完整的严格正性检查与宇宙层级检查**：
   - 若外部 `J` 在其构造子中以负位置使用了参数 `α`（如 `BadBox α` 含 `(α → False) → BadBox α`），展开后 `_aux_nested` 的构造子直接出现 `Tree → False`，立刻触发 `NegativeOccurrence` 拒绝！
   - 若外部 `J` 在函数体下使用参数 `α`（如 `Cov.mk : (U → α) → Cov α`），自动传播 `is_reflexive = true`！

### 4.3 还原、命名新鲜性与防劫持 (`restore_nested_rec`)
1. 在扩展互递归块 `I_ext` 上合成全部 recursors：
   - 主递归子：`I.rec`（对每个 `I ∈ types`）；
   - 辅助递归子：`I_0.rec_1, ..., I_0.rec_{num_nested}`（其中 `I_0 = types[0].name`）。
2. 将所有递归子类型与 `RecursorRule.rhs` 中的临时内部名称 `_aux_nested_k`、`_aux_nested_k.ctor`、`_aux_nested_k.rec` **彻底还原**为 `J.{ls} q_0..q_{m-1}`、`J.ctor.{ls} q_0..q_{m-1}` 与 `I_0.rec_k`：
   - **封堵 `bad/bugs/nested-name-capture.ndjson`**：导出 `rule.rhs` 中若残留 `_nested.Cov_1.rec` 等未声明临时名，既无法通过常量存在性检查，也会与内核合成的还原后 `rhs` 严格 $\alpha$-比对失败！
3. **封堵 `bad/bugs/nested-rec-hijack.ndjson`**：
   - 每个 `I_0.rec_k` 必须尚未在环境中存在（防止攻击者提前定义恶意 `def Tree.rec_1` 并省略导出 `Tree.rec_1`）；
   - 导出 `recs` 的数量与名称集合必须严格包含全部 `I.rec` 与 `I_0.rec_1 .. I_0.rec_{num_nested}`。
4. **封堵 `bad/bugs/nested-rec-rule-nfields.ndjson`**：
   - 每条 `RecursorRule` 的 `nfields` 必须严格等于目标构造子（无论是块内构造子还是外部嵌套构造子 `J.ctor`）的真实 `num_fields`！

---

## 5. 大消去 / Subsingleton 消除判定 (`can_elim_to_type`)

> 对齐 `lean4/src/kernel/inductive.cpp::check_elim_only_at_universe_zero`，并经 `bad/bugs/large-elim-param`、`bad/bugs/large-elim-prop-bool`、`good/076_sortElimPropRec`、`good/077_sortElimProp2Rec` 精准校准。

令归纳类型结果宇宙为 `ind_level`（已由 `whnf` 提取）。首先定义两个宇宙谓词：

- `level_is_zero(l)`：对**所有**宇宙参数赋值，`l` 恒等于 `0`：
  - `Zero` → `true`
  - `Succ(_)` | `Param(_)` → `false`
  - `Max(a, b)` → `level_is_zero(a) && level_is_zero(b)`
  - `IMax(_, b)` → `level_is_zero(b)`
- `level_is_not_zero(l)`：对**所有**宇宙参数赋值，`l` 恒严格大于 `0`：
  - `Zero` | `Param(_)` → `false`（**关键：`Param(u)` 可能取 `0`！**）
  - `Succ(_)` → `true`
  - `Max(a, b)` → `level_is_not_zero(a) || level_is_not_zero(b)`
  - `IMax(_, b)` → `level_is_not_zero(b)`

### 判定公式 (`can_elim_to_type`)
1. **若 `level_is_not_zero(ind_level)` 为 `true`**（必然位于 `Type _`，绝不可能坍缩为 `Prop`）：
   - 返回 **`true`**（允许大消去，递归子新增首宇宙参数 `u_elim`）。
2. **否则（`ind_level` 可能为 `0`，包括 `Zero`、`Param(u)`、`IMax(_, 0)`、`IMax(_, Param(u))`）**：
   - 若 `types.len() > 1 || num_nested > 0`（互递归或嵌套 `Prop`）：返回 **`false`**。
   - 若 `ctors.len() == 0`（如 `False`、`PEmpty.{u}`）：返回 **`true`**。
   - 若 `ctors.len() == 1`（单构造子 `c`）：
     - 返回 **`true` 当且仅当** `c` 的每一个字段 `f_j`（类型 `T_j`）满足以下两条之一：
       1. `T_j` 是 `Prop`（`whnf(infer_type(T_j)) == Sort(l_j) && level_is_zero(l_j)`）；**或**
       2. `f_j` 对应的绑定变量**直接以裸变量形式（不经任何函数包裹，如 `id f_j` 不算！）**出现在构造子返回类型的至少一个**索引实参**位置（精准匹配 `good/076_sortElimPropRec` = `true` vs `good/077_sortElimProp2Rec` = `false`！）。
   - 若 `ctors.len() >= 2`（如 `Or`、`NewBool : Prop`、`MyBool.{u} : Sort u`）：返回 **`false`**（拦截 `bad/bugs/large-elim-prop-bool` 与 `bad/bugs/large-elim-param`！）。

---

## 6. `is_k` (K-like Reduction) 判定与运行期契约

> 对齐 `lean4/src/kernel/inductive.cpp::is_k_target`，经 `True` / `Eq` / `PUnit.{u}` / `And` / `Acc` / `False` / `Nat` / `bad/bugs/nat-rec-k-lie` / `bad/bugs/rec-k-lie` / `bad/tutorial/100_ruleKbad` / `101_ruleKAcc` 验证。

### 6.1 声明期判定公式 (`compute_is_k`)
一个归纳类型 `I` 的主递归子允许 `k = true` **当且仅当以下 5 条全部满足**：
1. `level_is_zero(I.result_level)` 为 `true`（必须是严格 `Prop`；`PUnit.{u}` 的 `Param(u)` 不满足，故 `PUnit.rec.k == false`！）；
2. `I.all.len() == 1`（非互递归）；
3. `I.num_nested == 0`（非嵌套）；
4. `I.ctors.len() == 1`（恰有 1 个构造子）；
5. 该唯一构造子有 **0 个字段**（`ctor.num_fields == 0`！故 `And` (2 字段)、`Acc` (2 字段)、`SortElimProp` (2 字段) 均 `k == false`，而 `True` (0 字段)、`Eq` (2 params, 1 index, 0 fields) 均 `k == true`！）。

导出 `rec.k` 必须严格等于 `compute_is_k(...)`（拦截 `bad/bugs/nat-rec-k-lie.ndjson` 与 `bad/bugs/rec-k-lie.ndjson`）。

### 6.2 运行期 K-like 归约契约（交接 2 号 `whnf.rs`）
当 `rec.k == true` 且主前提 `major` 不归约为构造子应用时，**仅当**以下全部成立才允许触发 K-like 归约（将 `rec params motive minor indices major` 归约为 `minor`）：
1. `whnf(infer_type(major))` 为 `I.{ls} p_0 ... p_{n-1} idx_0 ... idx_{m-1}`；
2. 构造子 `c.{ls} p_0 ... p_{n-1}` 推断类型经 `whnf` 后为 `I.{ls} p_0 ... p_{n-1} cidx_0 ... cidx_{m-1}`；
3. 对每个索引位置 `r ∈ 0..m`，**必须满足 `is_def_eq(idx_r, cidx_r)`**（拦截 `bad/tutorial/100_ruleKbad.ndjson` 与 `bad/bugs/k-rec-conv.ndjson`！）。

---

## 7. Primitive Projection (`.proj`) 安全护栏与 Structure-$\eta$ 边界

> 对齐 `lean4/src/kernel/type_checker.cpp::infer_proj`，并精准校准全部 13 个真实 `.proj` 与 Structure-$\eta$ 正反例（`good/089`、`bad/090`、`good/091`、`bad/092`、`bad/093`、`bad/094`、`bad/087`、`bad/088`、`bad/096`、`bad/097`、`proj-non-structure`、`proj-of-imax-prop`、`proj-of-param-prop`、`proj-of-stuck-prop`、`proj-of-subst-prop`、`other/proj-of-prop`、`nested-unused-param`）。

### 7.1 `.proj` 结构资格前提（8 道铁门）
校验表达式 `Proj(struct_name, field_idx, e)`（其中 `e : struct_expr_ty`）：
1. `struct_name` 必须是已校验的归纳类型 `I`；
2. `I.all.len() == 1`（禁止对互递归类型投影，同时加固 `proj-of-imax-prop`）；
3. `I.ctors.len() == 1`（仅允许单构造子，封堵 `proj-non-structure`、`088_projNotStruct`）；
4. `I.num_indices == 0`（禁止对带索引归纳类型投影）；
5. `!I.is_rec && I.num_nested == 0`（禁止对递归或嵌套归纳类型投影，封堵 `nested-unused-param` 对递归/嵌套结构 `E` 的 `.proj`！）；
6. `field_idx < ctor.num_fields`（禁止越界投影，封堵 `087_projOutOfRange`）；
7. `whnf(struct_expr_ty)` 必须为 `Const(struct_name, inst_levels)` 应用于恰好 `I.num_params` 个参数 `param_args`（封堵 `096_projIndexData`、`097_projIndexData2` 以及 `nested-unused-param` 中的 `w.C#0` 类型错配！）。

### 7.2 `.proj` 对 `Prop` 的精准保护规则（封堵全部历史 CVE！）
8. **判定 `is_prop_struct`（双重锁定）**：
   - 计算 `is_prop_struct = is_prop_type(whnf_struct_ty) || I.is_prop`，其中 `is_prop_type(T)` 必须对 **`infer_type(T)` 调用完整 `whnf`** 后检查 `Sort(l) && level_is_zero(l)`！
   - **安全意义**：
     - 封堵 `proj-of-imax-prop`（`Sort(imax 1 0)` 规范化为 `0`）；
     - 封堵 `proj-of-param-prop`（`PBox Bool : Sort 0`）；
     - 封堵 `proj-of-stuck-prop` 与 `proj-of-subst-prop`（`Owner witness` 的类型 `gate witness` 经 K-归约 + `whnf` 后为 `Sort 0`，绝不可只看未实例化的语法声明体！）；
     - 封堵 `other/proj-of-prop`（`Wrapper : Prop`）。
9. **沿实例化后的构造子字段望远镜遍历 `i = 0 ..= field_idx`**：
   - 先将 `ctor.ty` 代入 `inst_levels` 与 `param_args`；
   - 对每个前置字段 `i < field_idx`，取当前 `ForallE(dom_i, body_i)`：
     - **检查 `has_loose_bvar(body_i, 0)`**（字段 `i` 是否在**剩余整个望远镜**的任意位置被引用，不仅限于字段 `field_idx` 本身！）：
       - 若为 **`true`**：
         - **若 `is_prop_struct && !is_prop_type(dom_i)` → 立即拒绝 `PropProjDependsOnNonPropField`！**
           - 精确拦截 `bad/093_projProp5`（字段 4 `Eq ... f3 f3` 依赖非 `Prop` 字段 3）；
           - 精确拦截 **`bad/094_projProp6`**（虽然字段 5 本身是 `Prop` 且不直接引用字段 3，但字段 4 在剩余望远镜 `body_3` 中引用了非 `Prop` 字段 3，沿望远镜替换 `x.3` 本身非法！）；
         - 实例化 `body_i := subst(body_i, 0, Proj(struct_name, i, e))`。
       - 若为 **`false`**（字段 `i` 未被后续任何字段依赖）：
         - 直接降阶 `body_i := lower_loose_bvar(body_i, 0)`，**不因无关前置非 `Prop` 字段误拒**（精确放行 **`good/091_projProp3`**！）。
   - 到达目标字段 `i == field_idx`，取 `ForallE(dom_target, _)`：
     - **若 `is_prop_struct && !is_prop_type(dom_target)` → 立即拒绝 `PropProjNonPropField`！**
       - 精确放行 `good/089_projProp1`、`good/091_projProp3`、`good/perf/prop-struct-projections`；
       - 精确拦截 `bad/090_projProp2`、`bad/092_projProp4`、`proj-of-param-prop`、`proj-of-imax-prop`、`proj-of-subst-prop`、`other/proj-of-prop`。
   - 返回目标字段类型 `dom_target`。

### 7.3 Structure-$\eta$ 适用边界 (`StructureEtaInfo`)
供 2 号 `defeq.rs` 使用的 `StructureEtaInfo.eligible` 为 `true` 当且仅当：
`all.len() == 1 && num_nested == 0 && ctors.len() == 1 && num_indices == 0 && !is_rec && !level_is_zero(result_level)`。
运行期应用 Structure-$\eta$ 时还必须额外满足：
1. 当前实例化类型 `struct_ty` 满足 `!is_prop_type(struct_ty)`（避免对 `PUnit.{0}` 走 Structure-$\eta$，应由 Proof Irrelevance 优先处理）；
2. 待比较项的**推断类型**经 `whnf` 后必须是满应用的 `I.{ls} p_0 ... p_{n-1}`，绝不可对未满应用的构造子常量（如 `Box.mk : Bool → Box`）触发 Structure-$\eta$（拦截 `bad/bugs/eta-ctor-alias.ndjson`、`bad/tutorial/111_indexedUnitEta`、`113_indexedStructEta`、`125_accRecNoEta`）。

---

## 8. Recursor 类型与归约规则核对（封堵 Proof-Irrelevance 投毒）

对块内每个预期的 recursor（主 `I.rec` 及嵌套辅助 `I_0.rec_1..I_0.rec_{num_nested}`）：

1. **`level_params` 核对**：
   - 若 `can_elim_to_type` 为 `true`：`rec.level_params.len() == ind.level_params.len() + 1`，`rec.level_params[1..] == ind.level_params`，且 `u_elim = rec.level_params[0]` 不在 `ind.level_params` 中。
   - 若 `can_elim_to_type` 为 `false`：`rec.level_params == ind.level_params`（无额外消去宇宙参数！）。
2. **元数据精确核对**：
   - `rec.all == block_names`
   - `rec.num_params == ind.num_params`
   - `rec.num_indices == target_ind.num_indices`
   - `rec.num_motives == types.len() + num_nested`
   - `rec.num_minors == sum(ctors of all types in extended block)`
   - `rec.k == (is_primary && compute_is_k(...))`
   - `rec.is_unsafe == ind.is_unsafe`
3. **规则数组核对**：
   - `rec.rules.len() == target_ind.ctors.len()`；
   - 对每个 `j`，`rec.rules[j].ctor == target_ind.ctors[j]` 且 `rec.rules[j].nfields == target_ctor_j.num_fields`（封堵 `nested-rec-rule-nfields`）。
4. **严格结构 $\alpha$-等价核对（核心防投毒防线）**：
   - 内核用 `rec.level_params`（含导出 `u_elim` 名称）独立合成标准 `expected_rec_type` 与每条 `expected_rule_rhs`；
   - 对 `rec.ty` 与 `expected_rec_type`、以及每条 `rule.rhs` 与 `expected_rule_rhs` 调用 **`expr_strict_alpha_eq`**（剥离 `MData`、忽略 binder 名与 `BinderInfo`、宇宙层级精确结构匹配，**绝对关闭 $\beta/\zeta/\delta$/Proof Irrelevance**！）；
   - **安全意义**：彻底封堵利用 `Prop` 的 Proof Irrelevance 在 `rec.type` 或 `rule.rhs` 偷换非法项的攻击（`rec-type-proof-irrel`、`rec-rule-proof-irrel`、`rec-rule-proof-irrel-nested`、`rec-rule-wrong-arg`、`unit-rec-rule`、`nat-rec-rules`、`rec-missing-ih`、`nested-name-capture`）。

---

## 9. Quotient 校验规范 (`src/kernel/quot.rs`)

对齐 `lean4/src/kernel/quot.cpp` 与全部 `good/` 样本（`init-prelude`、`126..131`）：
1. 前置依赖：`Eq` 必须已作为合法归纳类型声明（名称 `Eq`，1 个宇宙参数 `[u]`，`num_params = 2`，`num_indices = 1`，精确类型 `∀ (α : Sort u) (a : #0) (b : #1), Sort 0`）。
2. 4 个 `QuotKind` 必须具备精确的常量名、无重复宇宙参数数量、依赖顺序与严格结构类型（去 `MData`）：
   - `QuotKind::Type`：名 `Quot`，`level_params = [u]`，依赖 `Eq`，类型 `∀ (α : Sort u) (r : α → α → Prop), Sort u`
   - `QuotKind::Ctor`：名 `Quot.mk`，`level_params = [u]`，依赖 `Quot`，类型 `∀ (α : Sort u) (r : α → α → Prop) (a : α), Quot.{u} α r`
   - `QuotKind::Lift`：名 `Quot.lift`，`level_params = [u, v]`（`u ≠ v`），依赖 `Eq` + `Quot`，类型 `∀ (α : Sort u) (r : α → α → Prop) (β : Sort v) (f : α → β) (_ : ∀ a b, r a b → Eq.{v} β (f a) (f b)) (_ : Quot.{u} α r), β`
   - `QuotKind::Ind`：名 `Quot.ind`，`level_params = [u]`，依赖 `Quot` + `Quot.mk`，类型 `∀ (α : Sort u) (r : α → α → Prop) (β : Quot.{u} α r → Prop) (mk : ∀ a, β (Quot.mk.{u} α r a)) (q : Quot.{u} α r), β q`
3. 重复声明任意 `QuotKind` 一律拒绝；类型不匹配立即拒绝（封堵 `bad/bugs/quot-bad-type.ndjson`）。
4. `Quot.sound` 在 `lean4export` 中按普通 `Decl::Axiom` 导出，通过常规公理类型检查即可。

---

## 10. `/root/fast-lean-kernel-assets/bad/` 真实攻击用例全量映射表

下表基于对 `/root/fast-lean-kernel-assets/bad/` 真实 NDJSON 文件的逐例实测解包，建立「真实攻击文件 → 漏洞机理 → 拦截规则 → 负责函数」闭环：

| # | 真实反例文件 (`bad/...`) | 攻击机理 | 拦截规则（节） | 负责函数 / 模块 |
| :-: | :--- | :--- | :---: | :--- |
| 1 | `bugs/inductive-forged-all.ndjson` | 第二块 `Fake` 伪造 `all=[False, Fake]` 并声明 `Fake.mk : False` | §1.1, §3.1 | `validate_inductive_block_structure` + `check_valid_ind_app` |
| 2 | `bugs/inductive-split-all.ndjson` | 互递归 `[A, B]` 将 `all` 拆成 `[A]` 和 `[B]` 逃避 `B → False` 负位置检查 | §1.1, §3.2 | `validate_inductive_block_structure` + `check_arg_positivity` |
| 3 | `bugs/large-elim-param.ndjson` | `MyBool.{u} : Sort u`（2 构造子）声称大消去 `MyBool.rec.{v, u}`，实例化 `u=0` 破 `Prop` | §5, §8 | `can_elim_to_type` (`level_is_not_zero(Param)=false`) + `validate_recursor_metadata` |
| 4 | `bugs/large-elim-prop-bool.ndjson` | `NewBool : Prop`（2 构造子）声称大消去 `NewBool.rec.{u}` 推出 `true = false` | §5, §8 | `can_elim_to_type` + `validate_recursor_metadata` |
| 5 | `bugs/nested-name-capture.ndjson` | `Shadow.rec` 规则体残留临时名 `_nested.Cov_1.rec`，随后用户自定义恶意 `def _nested.Cov_1.rec` | §1.2, §4.3, §8 | 常量存在性检查 + `restore_nested_rec` + `expr_strict_alpha_eq` |
| 6 | `bugs/nested-rec-hijack.ndjson` | 预先定义恶意 `def Tree.rec_1`，随后嵌套 `Tree` 省略导出 `Tree.rec_1` 让 `Tree.rec` 劫持调用 | §1.3, §4.3 | `validate_inductive_block_structure` + 辅助递归子新鲜性/完备性检查 |
| 7 | `bugs/nested-rec-rule-nfields.ndjson` | `T.mk` 有 2 个字段，但 `T.rec` 规则谎称 `nfields=1` | §4.3, §8 | `validate_recursor_metadata` |
| 8 | `bugs/nested-unused-param.ndjson` | 嵌套 `L (E w) ((w.C#0).C#0)` 在未用参数藏非法 `.proj`（`w : W` 非 `C`），且对递归 `E` 做 `.proj` | §3.1, §4.1, §7.1 | 展开前原始 `ctor.ty` 完整类型检查 + `validate_proj_safety` |
| 9 | `bugs/quot-bad-type.ndjson` | `QUOT Quot.{u} : False` 伪造商类型签名 | §9 | `quot::validate_quot_decl` |
| 10 | `bugs/proj-non-structure.ndjson` | 对 2 构造子 `Bad` 做 `.Bad#0` 投影从 `True` 读出 `False` | §7.1 | `validate_proj_safety` (`NotStructureCtorCount`) |
| 11 | `bugs/proj-of-imax-prop.ndjson` | `ImaxProp : Sort(imax 1 0)`（实际为 `Prop` 且互递归）投影出 `Bool` | §7.1, §7.2 | `level_is_zero(imax(1,0))=true` + `validate_proj_safety` |
| 12 | `bugs/proj-of-param-prop.ndjson` | `PBox (α : Type) : Prop`，对 `PBox Bool` 投影出 `Bool` | §7.2 | `validate_proj_safety` (`PropProjNonPropField`) |
| 13 | `bugs/proj-of-stuck-prop.ndjson` | `Native64ResultSortOwner` 结果类型依赖自由 `x : Bool` 呈卡死 `Gate.rec`，且事后投影 `Bool` | §2.1, §7.2 | `check_inductive_types` (`NonSortResult`) + `validate_proj_safety` |
| 14 | `bugs/proj-of-subst-prop.ndjson` | `PR14806Subst.Owner (h : P) : gate h` 经 K-归约实为 `Prop`，事后投影 `Bool` | §7.2 | `validate_proj_safety`（对 `infer_type(struct_ty)` 做完整 `whnf`！） |
| 15 | `bugs/rec-of-subst-prop.ndjson` | `Issue.Owner (h : GateP) : resultSort h` + 缓存/归约混淆试图让 `Empty == Unit` | §2.1, §8 | `check_inductive_types` + 2 号无污染缓存 & 类型推导 |
| 16 | `other/proj-of-prop.ndjson` | `Wrapper : Prop`（字段 `p : False`）在非法构造或 `Prop` 投影路径 | §7.2 | 类型检查（`True.intro : False`）+ `validate_proj_safety` |
| 17 | `bugs/ctor-num-fields.ndjson` | `S.mk (f : Bool) : S` 谎称 `numFields=0` 欺骗 0 字段 Structure-$\eta$ | §3.1 | `check_ctor_positivity` (`CtorFieldCountMismatch`) |
| 18 | `bugs/eta-ctor-alias.ndjson` | `BoxFn := Bool → Box`，试图用 Structure-$\eta$ 让 `f = Box.mk` | §7.3 | `StructureEtaInfo`（仅限满应用结构类型，非未满应用构造子） |
| 19 | `bugs/nat-rec-k-lie.ndjson` | `Nat.rec`（`Sort 1`, 2 构造子）谎称 `k = true` | §6.1, §8 | `compute_is_k` + `validate_recursor_metadata` |
| 20 | `bugs/rec-k-lie.ndjson` | `MyBool.rec`（`Sort 1`, 2 构造子）谎称 `k = true` | §6.1, §8 | `compute_is_k` + `validate_recursor_metadata` |
| 21 | `bugs/k-rec-conv.ndjson` | K-like 归约未正确核对索引等价 | §6.2 | 2 号 `whnf.rs` 按 §6.2 校验索引 `is_def_eq` |
| 22 | `bugs/rec-missing-ih.ndjson` | `step` 字段类型含卡死 `Gate.rec ... Owner ... h`，且规则 RHS 丢失 `child_ih` | §3.2, §8 | `check_arg_positivity` (`NonPositiveOccurrence`) + `expr_strict_alpha_eq` |
| 23 | `bugs/rec-type-proof-irrel.ndjson` | `Q.rec` 类型中在 `Prop` 位置偷换 `(id (Box false) (Box.mk true))` 利用 Proof Irrel 蒙混 | §8 | `expr_strict_alpha_eq`（零 Proof Irrel 核对 `rec.ty`！） |
| 24 | `bugs/rec-rule-proof-irrel.ndjson` | `J.rec` 规则 RHS 返回 `id (motive j1) (Box.mk true)` 利用 `Prop` Proof Irrel 蒙混 | §8 | `expr_strict_alpha_eq`（零 Proof Irrel 核对 `rule.rhs`！） |
| 25 | `bugs/rec-rule-proof-irrel-nested.ndjson` | 嵌套 `N.rec_1` 的 `And.intro` 规则 RHS 偷换 `Box.mk true` 利用 Proof Irrel 蒙混 | §8 | `expr_strict_alpha_eq`（对全部辅助嵌套递归子规则同样执行！） |
| 26 | `bugs/rec-rule-wrong-arg.ndjson` | `W.rec` 的 `W.mk` 规则 RHS 把 `#0` 篡改为常量 `Bool.true` | §8 | `expr_strict_alpha_eq` |
| 27 | `bugs/unit-rec-rule.ndjson` | `PUnit.rec` 的 `PUnit.unit` 规则 RHS 返回 `PUnit.unit` 而非 `#0` (`unit` minor) | §8 | `expr_strict_alpha_eq` |
| 28 | `bugs/nat-rec-rules.ndjson` | `Nat.rec` 的 `Nat.succ` 规则 RHS 篡改为返回 `zero` minor (`#2`) | §8 | `expr_strict_alpha_eq` |
| 29 | `bugs/orphan-rec.ndjson` | 块内塞入 `all=[]` 的伪递归子 `rogue : False` | §1.1, §1.3 | `validate_inductive_block_structure` + `recs` 集合比对 |
| 30 | `other/orphan-ctor.ndjson` | 块内塞入 `induct=Orphan` 的伪构造子 `rogue : False` | §1.3 | `validate_inductive_block_structure` (`CtorUnknownInductive`) |
| 31 | `other/extra-rec.ndjson` | 块内塞入 `all=[False]` 的额外伪递归子 `rogue : False` | §1.3, §8 | `recs` 精确数量与名称比对 (`RecursorCountMismatch`) |
| 32 | `other/inductive-undeclared-universe.ndjson` | `U.[] : Sort(u)` 使用未声明宇宙参数 `u` | §1.2 | `check_expr_level_params_closed` (`UndeclaredLevelParam`) |
| 33 | `tutorial/046` & `047_inductBadNonSort*` | 归纳类型结尾不是 `Sort _` | §2.1 | `check_inductive_types` (`NonSortResult`) |
| 34 | `tutorial/048_inductLevelParam` | `levelParams = ['u', 'u']` 重复 | §1.2 | `validate_inductive_block_structure` (`DuplicateLevelParam`) |
| 35 | `tutorial/049_inductTooFewParams` | `numParams = 2` 但类型仅 1 个 `∀` | §2.1 | `check_inductive_types` (`ParamCountMismatch`) |
| 36 | `tutorial/050` & `051` & `052` | 构造子参数类型错 / 返回参数顺序错 / 返回宇宙顺序错 | §3.1 | `check_ctor_positivity` + `check_valid_ind_app` |
| 37 | `tutorial/053_inductInIndex` & `118_reflOccInIndex` | 归纳类型出现在返回或递归字段的索引实参中 | §3.1, §3.2 | `check_valid_ind_app` (`InductiveInIndex`) |
| 38 | `tutorial/054_indNeg` & `057_indNegReducible` & `117_reflOccLeft` | 负位置递归（含可归约消除但语法仍含 `I` 的 `constType aType I`） | §3.2 | `check_arg_positivity`（不对 `ForallE.dom` 做 `whnf`！） |
| 39 | `tutorial/056_reduceCtorType.mk` | 构造子返回类型是未归约 `id (Sort 1) I` | §3.1 | `check_ctor_positivity`（不对构造子外层结果做 `whnf`！） |
| 40 | `tutorial/061_typeWithTooHighTypeField` | `Sort 1` 归纳类型含 `Sort 1` 字段（类型 `Sort 2 > Sort 1`） | §2.2 | `check_universe_constraints` (`UniverseConstraintViolation`) |
| 41 | `tutorial/073_BogusRecursor` & `136_misnamed_rec_user` | 伪造递归子类型或篡改递归子名 `not_rec` | §1.3, §8 | `validate_recursor_metadata` + `expr_strict_alpha_eq` |
| 42 | `tutorial/087` & `088` & `090` & `092` & `093` & `094` & `096` & `097` | `.proj` 越界 / 非结构 / `Prop` 投影非 `Prop` 字段 / 中间非 `Prop` 依赖 (`093`/`094`) / 类型错配 | §7.1, §7.2 | `validate_proj_safety` |
| 43 | `tutorial/100_ruleKbad` & `101_ruleKAcc` | K-like 索引不等 / `Acc` 有 2 字段非 K-like | §6.1, §6.2 | `compute_is_k` + 2 号 K-like 归约 |
| 44 | `tutorial/111_indexedUnitEta` & `113_indexedStructEta` & `125_accRecNoEta` | 带索引结构或递归结构禁止 Structure-$\eta$ | §7.3 | `compute_structure_eta_info` |
| 45 | `tutorial/133..139` | 归纳/构造子/递归子重名冲突 | §1.1, §1.3 | `validate_inductive_block_structure` (`DuplicateName` / `NameAlreadyDeclared`) |

---

## 11. 跨模块接口契约需求清单（回报 0 号总控 & 2 号 NbE）

### 11.1 对 0 号总控（`src/types.rs`）的接口需求
1. **原子归纳块表示 (`Decl::InductiveBlock`)**：
   - `lean4export` v3.1.0 原生导出 `{"inductive": {"types": [...], "ctors": [...], "recs": [...]}}`。当前 `src/types.rs` 将其拆成三个平级变体 `Decl::Inductive` / `Decl::Constructor` / `Decl::Recursor`，会丢失块边界信息，导致无法精确拦截 `inductive-split-all`、`orphan-ctor`、`orphan-rec`、`extra-rec`、`nested-rec-hijack`。
   - **建议**：在 `Decl` 中合并为 `Decl::InductiveBlock { types: Box<[InductiveInfo]>, ctors: Box<[ConstructorInfo]>, recs: Box<[RecursorInfo]> }`（或在 `GlobalArena` 保留 `inductive_blocks` 分组索引，并在 `decl_by_name` 中仍可按名字检索到各 `Inductive`/`Constructor`/`Recursor`）。
2. **`ExprTag::FVar` 或 Tier-2 局部上下文打开表示**：
   - 在检查 `ind.ty`、`ctor.ty`、嵌套展开和合成 `RecursorInfo` 时，需要打开 `ForallE` 绑定体进入局部上下文调用 `whnf` / `infer_type` / `is_def_eq`。需确认 2 号与 1 号采用的是 Tier-2 scratch `FVar` 还是显式 `LocalCtx`（`Level` / de Bruijn level）。
3. **Arena 便捷构造/插入 API（Tier-1/Tier-2）**：
   - 合成期望 `RecursorInfo`（含嵌套展开与还原）及 `.proj` 类型望远镜实例化时，需要在 Tier-2 scratch arena 中构造临时 `ExprId`（`App`/`ForallE`/`Lam`/`Const`/`Proj`/`BVar`/`Sort`）与 `LevelId`。

### 11.2 对 Track A / Role-2（`level.rs` / `whnf.rs` / `defeq.rs` / `infer.rs`）的回调接口需求
3 号已在 `src/kernel/inductive.rs` 中将所需回调收敛为两个 trait（`InductiveOracle` 与 `ProjOracle`），需要 2 号提供以下能力实现：
1. `level::is_leq(arena, lhs, rhs) -> bool`（含 `imax` 零/非零参数情况分裂）与 `level::is_equiv(arena, lhs, rhs) -> bool`；
2. `whnf(ctx, e) -> Expr`（包含 $\beta/\zeta/\delta/\iota$/K-like 归约，用于归纳结果 `Sort` 提取、字段正性展开、`.proj` 类型检查与 `is_prop_type`）；
3. `infer_type(ctx, e) -> Result<Expr, KernelError>`（用于检查 `ind.ty`、`ctor.ty`（嵌套展开前！）、字段类型宇宙 `Sort(u_j)` 与 `is_prop_type`）；
4. `is_def_eq(ctx, a, b) -> Result<bool, KernelError>`（用于校验构造子前 `num_params` 个参数类型与归纳类型参数类型等价，以及互递归块内各类型参数望远镜等价）；
5. 替换/实例化操作：`subst_levels(e, lps, ls)`、`instantiate(body, arg)`（替换 `#0`）、`lower_bvar0(body)`。
6. 3 号反向向 2 号提供的查询结构：
   - `InductiveMetadata`（含 `is_rec`、`is_reflexive`、`is_prop`、`can_elim_to_type`、`is_k`、`structure_eta: StructureEtaInfo`）；
   - `validate_proj_safety(...)`（在 `infer.rs` 推导 `ExprTag::Proj` 类型时直接调用！）。
