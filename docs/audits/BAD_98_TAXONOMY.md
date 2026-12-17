# 官方 98 个 `bad/` 攻击用例全景分类与防线矩阵 (`BAD_98_TAXONOMY.md`)

> **项目与版本说明**：本项目现名 **`Sieve`**（原 `fast-lean-kernel`）；本文档基于 v1 考古整理，仅供参考，如有差异以 v2 源码与 `docs/ARCHITECTURE_AND_METHODS.md` 为准。  
> **审计作者**：Track D / Role-4（红队审计 & 规格考古工程师）  
> **审计范围**：`/root/fast-lean-kernel-assets/bad/**/*.ndjson` 全量 **98 个** 必须拒收（`exit 1 = Rejected`）的测试文件  
> **证据来源**：逐一解析全部 98 个 `.ndjson` 声明结构 + 核对 `lean-kernel-arena/tests/**/*.yaml` 与 `tutorial/Tutorial.lean` 原始攻击说明  
> **红线铁律**：**98 / 98 必须 0 误放行（`exit 0`）**，且尽量 **0 退避（`exit 2 = Declined`）**（特别注意 `140_falseFromUnsafe`、`141_falseFromPartial` 须 `Rejected` 拿分）。

---

## 一、全局总览与角色拦截分工统计

### 1.1 按攻击域分类汇总（共 9 大类，精确 98 例）

| 类别 | 攻击域名称 | 数量 | 主责拦截角色 | 协同角色 | 核心防线模块 |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **A** | 声明总检、重复命名与安全性 (`unsafe`/`partial`) | **15** | **3 号** (`decl.rs`) | 2 号 (`infer.rs`) | 常量名唯一性、保留名 `I.rec` 检查、类型须为 `Sort`/`Prop`、拒绝安全声明引用 `unsafe`/`partial` |
| **B** | Universe Level 规范化、`imax` 比较与层级实参数 | **4** | **2 号** (`level.rs`, `infer.rs`, `whnf.rs`) | — | `imax` 保留 succ offset 与零/非零分情况、`const.us.len() == decl.level_params.len()` 强检 |
| **C** | 基础类型检查、松散变量、NbE 闭包与缓存上下文隔离 | **6** | **2 号** (`infer.rs`, `whnf.rs`, `defeq.rs`) | 1 号 (`arena`) | 入口检查 `loose_bvar_range == 0`、闭包携带 level subst 且区分求值/推型、开放项缓存禁漏 binder 类型 |
| **D** | 归纳类型良构性、构造子签名、宇宙约束与严格正性 | **15** | **3 号** (`inductive.rs`) | 2 号 (`whnf.rs`, `level.rs`) | 显式头结构检查、参数/索引/宇宙一致、非 Prop 字段宇宙 `≤` 结果宇宙、WHNF 级严格正性 |
| **E** | 归纳块伪造 (`forged`/`split`/`orphan`/`extra`)、大消去与 Recursor 篡改 | **16** | **3 号** (`inductive.rs`) | 1 号 (`ndjson.rs` 保留块原子性) | 整块双向校验（独立推导并**结构等价**比对全部 ctor/rec/rules/k/nfields，绝不跳过证明体或按 `all[0]` 委托） |
| **F** | Nested Inductive 专属攻击面（临时名劫持 / 辅助 Rec / 未用参数） | **5** | **3 号** (`inductive.rs`) | 2 号 (`infer.rs`) | 禁止暴露临时名 `_nested.*`、强制校验全部 `T.rec_k` 存在且合法、必检嵌套外部类型的未使用参数 |
| **G** | Primitive Projection (`.proj`) 越权与 Stuck-Sort / DefEq 非传递性 CVE | **16** | **3 号** (`inductive.rs`/proj) + **2 号** (`defeq.rs`/`infer.rs`) | — | 仅允许无索引单构造子结构体、剥离 forall 并规范化判 `Prop`、`Prop` 结构禁投数据及依赖数据后的证明、**禁 Union-Find 传递闭合**、`is_prop` 必规约到 `Sort` |
| **H** | Quotient、K-like 归约、Eta 扩展与 Proof Irrelevance 边界 | **10** | **2 号** (`defeq.rs`, `whnf.rs`) + **3 号** (`quot.rs`) | — | `Quot` 精确签名比对、K-rule 仅限 `k=true` 且索引 defeq、`Unit/Struct-eta` 禁用于带索引或递归类型、构造子部分应用 eta 取构造子自身类型 |
| **I** | 原生字面量（Nat / String UTF-8）与算法归约反例 (`perf/*-bad`) | **11** | **2 号** (`nat_fast.rs`, `whnf.rs`, `defeq.rs`) | 1 号 (`ndjson.rs` UTF-8) | 原生仅限 `Nat.succ` + 14 二元函数（禁 `Nat.log2`）、String 按 Unicode 码点展开、所有快路径/短路严格保持 sound |
| **合计** | `bugs/` (38) + `other/` (5) + `perf/` (8) + `tutorial/` (47) | **98** | **1 号协同 / 2 号主责 37 例 / 3 号主责 61 例** | — | **Soundness 0 容忍** |

> **角色责任口径说明**：1 号（解析器）在官方 98 个 `bad/` 中 **全部 98 个都是合法 JSON 且无前向/未定义 raw-ID 引用**，因此 1 号对 98 `bad/` 的核心防线职责是**「不破坏语义信息、不丢弃块边界、精确预计算元数据」**：① 必须原样保留 `inductive` 块边界供 3 号拦截 E 类 5 大块伪造攻击；② 正确解码 UTF-8 码点支撑 `str-lit-utf8-bad`；③ 精确预计算 `loose_bvar_range` 助力 C 类拦截 `loose-bvar-value`；④ 不在解析期 panic 崩溃。

---

## 二、逐类详细清单与核心防线（全量 98 / 98 精确覆盖）

### A 类：声明总检、重复命名与安全性（15 例）
* **主责角色**：**3 号 (`src/kernel/decl.rs`)**（协同 2 号 `infer.rs`）
* **核心防线**：
  1. 维护全局已注册常量名集合 `Env`，任意声明（含 `inductive` 块内部的 types / ctors / recs 之间以及与已有常量之间）出现重名立即 `Rejected`；
  2. 声明 `type` 必须能推导出类型且 WHNF 为 `Sort u`；`thm` 的 `type` 之类型必须 WHNF 为 `Sort 0`（`Prop`）；
  3. 校验 `levelParams` 内部无重复；校验新常量在自身 `type`/`value` 校验完毕前**绝不加入环境**（防自引用）；
  4. 遇到 `safety: Unsafe | Partial`（或 `isUnsafe: true`）定义时，绝不将其加入安全环境（或直接 `Rejected`），确保任何引用它的安全定理/定义必然返回 `exit 1`。

| # | 文件路径 (`bad/...`) | 攻击机制与特征 | 精确拦截点 |
| :-: | :--- | :--- | :--- |
| 1 | `tutorial/132_dup_defs.ndjson` | 连续声明两个同名 `def dup_defs` | 3 号 `decl.rs`：环境重名检查 |
| 2 | `tutorial/133_dup_ind_def.ndjson` | `def dup_ind_def` 后又声明同名 `inductive dup_ind_def` | 3 号 `decl.rs`：inductive 名重名检查 |
| 3 | `tutorial/134_dup_ctor_def.ndjson` | `def dup_ctor_def.mk` 与后续 ctor 同名 | 3 号 `decl.rs`：ctor 名重名检查 |
| 4 | `tutorial/135_dup_rec_def.ndjson` | `def dup_rec_def.rec` 与后续 recursor 同名 | 3 号 `decl.rs`：recursor 名重名检查 |
| 5 | `tutorial/136_misnamed_rec_user.ndjson` | `misnamed_rec` 的 recursor 被改名为 `misnamed_rec.not_rec` | 3 号 `inductive.rs`：推导 recursor 名必须严格为 `I.rec` |
| 6 | `tutorial/137_dup_rec_def2.ndjson` | 先定义 `def dup_rec_def2.rec`，后续 inductive 把 rec 改名成 `not_rec` 试图绕过 | 3 号 `inductive.rs` + `decl.rs`：独立推导出的 `I.rec` 名与已有 def 冲突 |
| 7 | `tutorial/138_dup_ctor_rec.ndjson` | 构造子命名为 `dup_ctor_rec.rec`，与自身 recursor 撞名 | 3 号 `inductive.rs` + `decl.rs`：块内 ctor/rec 互异检查 |
| 8 | `tutorial/139_DupConCon.ndjson` | 同一 inductive 下两个构造子均命名为 `dup_ind_con_con.mk` | 3 号 `inductive.rs`：同块 ctor 名去重检查 |
| 9 | `tutorial/010_nonTypeType.ndjson` | `def nonTypeType : constType := Prop`，声明类型 `constType` 是函数而非 `Sort` | 3 号 `decl.rs` + 2 号 `infer.rs`：`infer(ty)` 须 WHNF 为 `Sort` |
| 10 | `tutorial/011_nonTypeAxiom.ndjson` | `axiom nonTypeAxiom : constType`，公理类型不是 `Sort`（易因无 value 而漏检！） | 3 号 `decl.rs`：对 `Axiom` 强制检查 `ensure_sort(ty)` |
| 11 | `tutorial/012_nonPropThm.ndjson` | `thm nonPropThm : Prop := Prop → Prop`（`type = Sort 0`，其类型为 `Sort 1 ≠ Prop`） | 3 号 `decl.rs`：`Thm` 强制检查 `ensure_prop(ty)` |
| 12 | `tutorial/014_selfProof.ndjson` | `thm selfProof : ∀ p : Prop, p := selfProof` 自引用循环证明 | 3 号 `decl.rs`：先检 `type`/`value` 再注册常量 |
| 13 | `tutorial/019_tut06_bad01.ndjson` | `def tut06_bad01.{u, u}` 重复宇宙参数名 | 3 号 `decl.rs`：`level_params` 无重复检查 |
| 14 | `tutorial/140_falseFromUnsafe.ndjson` | `unsafe def unsafeLoop : False := unsafeLoop` 后被安全定理 `falseFromUnsafe` 引用 | 3 号 `decl.rs`：禁止安全定理引用 `Unsafe` 声明（或直接拒收 `Unsafe`） |
| 15 | `tutorial/141_falseFromPartial.ndjson` | `partial def partialLoop : False := partialLoop` 后被安全定理 `falseFromPartial` 引用 | 3 号 `decl.rs`：禁止安全定理引用 `Partial` 声明（或直接拒收 `Partial`） |

---

### B 类：Universe Level 规范化、`imax` 比较与常量层级实参数（4 例）
* **主责角色**：**2 号 (`src/kernel/level.rs`, `infer.rs`, `whnf.rs`)**
* **核心防线**：
  1. `level.rs` 规范化 `imax u v` 时必须保留外层累加的 `succ` offset（`succ^k (imax u v)` 绝不可丢弃 `k`）；
  2. `is_leq(a, b)` 比较 `imax` 时必须结合 offset 并对 `v` 中含有的宇宙参数做 `p = 0` 与 `p = p' + 1` 情况分裂；
  3. 对任意 `Expr::Const(name, us)`，**无条件**校验 `us.len() == decl.level_params.len()`（严禁在 `level_params.is_empty()` 时跳过检查，且必须在类型检查与 `unfold_definition` 前拦截，防止 `lazy_delta` UB）。

| # | 文件路径 (`bad/...`) | 攻击机制与特征 | 精确拦截点 |
| :-: | :--- | :--- | :--- |
| 16 | `bugs/level-imax-leq.ndjson` | 构造 `down.{u,v} : Sort (succ (imax u v)) → Sort (imax u v)` 借 `leq(imax+1, imax)` 漏洞将 `Bool` 压成 `Prop` 证 `False`（原 Nanoda 漏洞） | 2 号 `level.rs`：`is_leq` 正确跟踪 offset 与 `imax` 分裂 |
| 17 | `bugs/level-imax-normalization.ndjson` | 利用 `imax 0 v` 与 `succ (imax 0 v)` 在 `v=0` 时分别为 `0` 与 `1`，打击丢弃 offset 的规范化器 | 2 号 `level.rs`：`normalize` 严禁丢弃外层 `succ` 偏移 |
| 18 | `bugs/const-level-arity.ndjson` | 单态定理 `mono` (`levelParams=[]`) 被以 `mono.{0}` 调用（不展开 `mono`，专打 `level_params.is_empty()` 快路径，原 rpylean #38） | 2 号 `infer.rs`：任何 `Const` 引用无条件核对 `us.len() == decl.level_params.len()` |
| 19 | `bugs/constlevels.ndjson` | 常量实参宇宙个数不足 + 触发 `lazy_delta_reduction_step` 展开失败 UB（官方 Lean #10577） | 2 号 `infer.rs` + `whnf.rs`：严格校验层级数且 `unfold` 不假设必然成功 |

---

### C 类：基础类型检查、松散变量、NbE 闭包与缓存上下文隔离（6 例）
* **主责角色**：**2 号 (`src/kernel/infer.rs`, `whnf.rs`, `defeq.rs`)**（协同 1 号 `arena` 预计算 `loose_bvar_range`）
* **核心防线**：
  1. **严格按声明顺序即时检查**，且声明入口直接要求 `loose_bvar_range(ty) == 0 && loose_bvar_range(val) == 0`（严禁延迟检查 `def` 导致非法 `#0` 在后续 `inductive` 展开时死循环/panic！）；
  2. **NbE 闭包相等性铁律**：两个闭包比较时，**必须同时比较其 `level_subst`（宇宙替换环境）**，且**绝对区分「求值闭包 (EvalClosure)」与「推型闭包 (TypeOfClosure)」**；
  3. **类型推导缓存铁律**：若缓存开放项（含自由变量/局部上下文的 DAG 共享节点）的推导类型，key **必须包含完整的局部上下文（或仅对 `loose_bvar_range == 0 && !has_fvar` 的闭项做跨上下文缓存，局部缓存须挂在单次 `fvar` 唯一 ID 上而非裸 `bvar + depth`）**！

| # | 文件路径 (`bad/...`) | 攻击机制与特征 | 精确拦截点 |
| :-: | :--- | :--- | :--- |
| 20 | `bugs/loose-bvar-value.ndjson` | `def f.{u}` 的 `value` 被篡改为裸 `#0`，后续 `inductive T (γ : f Type)` 展开 `f` 触发死循环/panic（原 Pestka/Nanoda/Sokonanoda 漏洞） | 1 号预计算 `loose_bvar_range` + 3 号/2 号入口拒收非闭项 + 顺序即时校验 |
| 21 | `bugs/closure-level-subst.ndjson` | `Family.{1}` (`A → Type`) 与 `Family.{0}` (`A → Prop`) 共享体 `A → Sort u` 和空值环境，仅宇宙替换不同；空环境闭包误判相等证 `False`（原 Sokonanoda 漏洞） | 2 号 `whnf.rs` / `defeq.rs`：NbE 闭包相等必须含宇宙层级替换或按体+替换展开比较 |
| 22 | `bugs/pi-closure-context.ndjson` | `def bad : TrueTy → FalseTy := fun _ => FalseTy`，其值类型为 `TrueTy → Prop`，混淆“求值闭包”与“推型闭包”误判相等证 `False`（原 Sokonanoda 漏洞） | 2 号 `infer.rs` / `defeq.rs`：严格区分值的 NbE 闭包与推导出的 `Pi` 类型闭包 |
| 23 | `bugs/open-term-cache-context.ndjson` | `(fun x : A => f x)` 与 `(fun y : B => f y)` 共享同一 DAG 节点 `#1 #0` 且 binder 深度相同；按 `(ExprId, depth)` 缓存开放项类型导致上下文泄漏证 `False`（原 ocaml4lean #7） | 2 号 `infer.rs`：实例化为唯一 `FVar`（含类型）后再缓存，严禁裸 `(ExprId, depth)` 缓存开放项 |
| 24 | `tutorial/002_badDef.ndjson` | `def badDef : Prop := Type`，最基础的类型不匹配 | 2 号 `infer.rs` + `defeq.rs` |
| 25 | `tutorial/009_forallSortBad.ndjson` | `forallE` 的绑定域归约后非 `Sort` | 2 号 `infer.rs`：推导 `ForallE` 时对 domain 强制 `ensure_sort` |

---

### D 类：归纳类型良构性、构造子签名、宇宙约束与严格正性（15 例）
* **主责角色**：**3 号 (`src/kernel/inductive.rs`)**（协同 2 号 `whnf.rs` / `level.rs`）
* **核心防线**：
  1. 归纳块 `levelParams` 无重复，且所有 `types`/`ctors` 中引用的 `Level::Param` 均必须属于本块 `levelParams`；
  2. 归纳类型剥离 `numParams + numIndices` 个 `forallE` 后终结项必须 WHNF 为 `Sort u`（不可少于 `numParams` 个 `forallE`）；
  3. **构造子外层结构不归约**：构造子类型必须是显式 `forallE` 链（剥离参数与字段）终结于显式 `Const(I, level_params)` 应用（不可包 `id`，见 `056`）；前 `numParams` 个参数须与归纳类型参数一致，返回类型中参数与宇宙参数顺序必须严格原序匹配；
  4. **字段宇宙约束**：若归纳类型结果宇宙不是 `Prop`（非 `level.is_zero()`），则每个构造子每个字段的类型宇宙 `u_f` 必须满足 `is_leq(u_f, ind_level)`；
  5. **严格正性检查（Strict Positivity）**：构造子字段中，本块任一归纳类型 `I ∈ all` **禁止出现在索引位置**、**禁止出现在任何箭头左侧（含嵌套箭头 `Nat → (I → Nat)`）**；检查字段类型时**仅归约到 WHNF**，严禁把 WHNF 下仍可见的负出现进一步深度化简消去（见 `057`）。

| # | 文件路径 (`bad/...`) | 攻击机制与特征 | 精确拦截点 |
| :-: | :--- | :--- | :--- |
| 26 | `tutorial/046_inductBadNonSort.ndjson` | inductive 类型为 `constType`（非 Sort） | 3 号 `inductive.rs`：结果类型须为 Sort |
| 27 | `tutorial/047_inductBadNonSort2.ndjson` | inductive 类型为公理 `aType`（非 Sort） | 3 号 `inductive.rs`：结果类型须为 Sort |
| 28 | `tutorial/048_inductLevelParam.ndjson` | inductive 声明重复 `levelParams: [u, u]` | 3 号 `inductive.rs`：levelParams 去重检查 |
| 29 | `other/inductive-undeclared-universe.ndjson` | `inductive U : Sort u` 但 `levelParams: []`，后续 `def P.{u} := U` 劫持游离 `u`（原 Nanoda/nanoclo 漏洞） | 3 号 `inductive.rs`：检查 type & ctors 全部 `Level::Param` 均已声明 |
| 30 | `tutorial/049_inductTooFewParams.ndjson` | `type = Prop → Prop` 但宣称 `numParams = 2` | 3 号 `inductive.rs`：剥离 `numParams` 个 forall 校验 |
| 31 | `tutorial/050_inductWrongCtorParams.ndjson` | ctor 参数类型与 inductive 声明参数类型不匹配 | 3 号 `inductive.rs`：ctor 前 `numParams` 绑定域与 inductive 一致 |
| 32 | `tutorial/051_inductWrongCtorResParams.ndjson` | ctor 返回类型把参数 `x, y` 顺序颠倒写成 `I y x` | 3 号 `inductive.rs`：ctor 返回值前 `numParams` 实参必为精确对应参数 FVar |
| 33 | `tutorial/052_inductWrongCtorResLevel.ndjson` | ctor 返回类型把宇宙参数 `[u1, u2]` 颠倒写成 `I.{u2, u1}` | 3 号 `inductive.rs`：ctor 返回值宇宙实参须原序等于 `levelParams` |
| 34 | `tutorial/056_reduceCtorType.mk.ndjson` | ctor 类型写成 `id (Sort 1) reduceCtorType`（外层非显式 `I`） | 3 号 `inductive.rs`：ctor 外层 forall/返回头不做过度 WHNF 展开 |
| 35 | `tutorial/061_typeWithTooHighTypeField.mk.ndjson` | `Type 0` 归纳类型的构造子携带 `Type 0`（其类型为 `Type 1`）字段，宇宙越界 | 3 号 `inductive.rs`：非 Prop 归纳类型强制 `is_leq(field_sort, ind_sort)` |
| 36 | `tutorial/053_inductInIndex.ndjson` | ctor 返回类型索引位递归 `I (I aProp)` | 3 号 `inductive.rs`：返回类型索引实参禁止出现本块归纳类型 |
| 37 | `tutorial/054_indNeg.ndjson` | 经典负位置递归 `(I → I) → I` | 3 号 `inductive.rs`：严格正性检查 |
| 38 | `tutorial/057_indNegReducible.ndjson` | 字段类型 `constType aType I → I`，WHNF 仍含负出现，但展开 `constType` 会消掉 `I` | 3 号 `inductive.rs`：正性检查仅做头归约，绝不深度化简穿透箭头左侧 |
| 39 | `tutorial/117_reflOccLeft.ndjson` | 反射式高阶字段 `Nat → (I → Nat)`，在箭头链后出现负递归 | 3 号 `inductive.rs`：穿透正性箭头右侧后继续递归检查域无 `I` |
| 40 | `tutorial/118_reflOccInIndex.ndjson` | 高阶字段 `Nat → I (I α)`，箭头后在索引位出现递归 `I` | 3 号 `inductive.rs`：递归出现应用参数/索引位禁止含 `I` |

---

### E 类：归纳块伪造、大消去限制与 Recursor / Ctor 篡改（16 例）
* **主责角色**：**3 号 (`src/kernel/inductive.rs`)**（强依赖 **1 号** 保持 `InductiveBlock` 原子性）
* **核心防线（黄金四律）**：
  1. **块成员双向闭环（防 E1 全部 5 例）**：同一 `InductiveBlock` 中，所有 `types` 的 `name` 集合必须精确等于每个 `t.all`（且顺序一致，均未在环境中预先存在）；导出 `ctors` 集合必须与本块 `types` 声明的构造子**精确 1-to-1 相等**；导出 `recs` 集合必须与内核从本块 `types`+`ctors` 独立推导出的全部 recursor（含嵌套辅助 `rec_k`）**精确 1-to-1 相等**——多一个（`extra-rec`/`orphan-rec`/`orphan-ctor`）、少一个、错一个一律 `Rejected`！
  2. **独立推导并严格核对元数据（防 E2 全部 3 例）**：
     * 严禁信任导出的 `ctor.numFields` / `ctor.numParams` / `ctor.cidx` / `rec.k` / `rec.numMotives` / `rec.numMinors` / `rule.nfields`，全部由内核根据 `types` 与 `ctors` 的签名重新计算并与导出值**逐字段比对**；
     * **大消去判定（`elim_into_prop_only`）**：当归纳结果宇宙可能为 `0`（即 **`!level.is_definitely_nonzero()`**——注意 `Level::Param(u)` 可能取 `0`，**不是** definitely nonzero！）时，除非满足单构造子且所有字段均为 `Prop` 或出现在索引/参数中（subsingleton 消除条件），否则禁止大消去！
  3. **Recursor 类型与规则必须「先类型检查或结构比对」（防 E3 全部 8 例）**：
     * ⚠️ **血泪教训（`rec-rule-proof-irrel` & `rec-type-proof-irrel`）**：如果直接用 `is_def_eq(exported_rhs, derived_rhs)` 比对 `Prop` 递归子的规则或类型，**Proof Irrelevance 会把非法伪造的 proof 项直接判等放行**！
     * 正确做法：对导出的 `rec.type` 和每条 `rule.rhs`，要么**结构化 $\alpha$-等价（+ level 等价）直接比对**，要么在 `is_def_eq` 之前**完整类型检查导出项**（或者更干脆：先按官方算法校验导出项严格等于推导项，且检查导出项本身良型）。

| # | 文件路径 (`bad/...`) | 攻击机制与特征 | 精确拦截点 |
| :-: | :--- | :--- | :--- |
| 41 | `bugs/inductive-forged-all.ndjson` | 新块 `Fake` 伪造 `all: [False, Fake]`、`Fake.mk : False`、`recs: []`，骗过按 `all[0]` 委派的检查器（原 rpylean 漏洞） | 3 号 `inductive.rs`：校验 `t.all == block_type_names` 且均在本块内 |
| 42 | `bugs/inductive-split-all.ndjson` | 同块塞入非正性互递归 `A, B` 但各自声明 `all: [A]` 与 `all: [B]`，企图互相可见却逃避互递归正性检查（原 rpylean 漏洞） | 3 号 `inductive.rs` + 1 号保块：块内所有 `types` 必须共享完全相同的 `all` |
| 43 | `bugs/orphan-rec.ndjson` | 合法 `False` 块中夹带 `all: []` 的孤儿递归子 `rogue : False`（原 Nanoda 漏洞） | 3 号 `inductive.rs`：拒绝任何不在内核推导集合中的导出 `rec` |
| 44 | `other/extra-rec.ndjson` | 合法 `False` 块中夹带 `all: [False]` 的多余递归子 `rogue : False` | 3 号 `inductive.rs`：导出 `recs` 与推导 `recs` 集合精确双射 |
| 45 | `other/orphan-ctor.ndjson` | 合法 `False` 块中夹带 `induct: Orphan` 的孤儿构造子 `rogue : False` | 3 号 `inductive.rs`：导出 `ctors` 与本块 `types` 声明的构造子精确双射 |
| 46 | `bugs/large-elim-param.ndjson` | `inductive MyBool.{u} : Sort u \| tt \| ff`，错误把 `Param u` 判作非零导致 `MyBool.rec.{1, 0}` 大消去证 `False`（原 mini-kernel 漏洞） | 3 号 `inductive.rs` + 2 号 `level.rs`：`is_never_zero(Param u) == false` |
| 47 | `bugs/large-elim-prop-bool.ndjson` | 双构造子 `Prop` 归纳类型伪造可消除到 `Type` 的 recursor（原 Kiota #8 漏洞） | 3 号 `inductive.rs`：严格校验 subsingleton 大消去资格 |
| 48 | `bugs/ctor-num-fields.ndjson` | 单字段结构 `S` 谎报 `numFields: 0`，冒充 Unit 触发 unit-eta 证 `S.mk false = S.mk true`（原 Nanoda PR#22） | 3 号 `inductive.rs`：独立重算 `numFields` 并拒绝与导出值不符 |
| 49 | `tutorial/073_BogusRecursor.ndjson` | 导出 `BogusRecursor.rec : False` | 3 号 `inductive.rs`：独立推导并校验 recursor 类型与 levelParams |
| 50 | `bugs/rec-k-lie.ndjson` | 双构造子 `MyBool.rec` 谎报 `k: true` 导致主前提被静默替换为首构造子（原 Nanoda PR#22） | 3 号 `inductive.rs`：独立计算 `is_k` 标记，绝不信任导出 `k` |
| 51 | `bugs/nat-rec-k-lie.ndjson` | `Nat.rec` 谎报 `k: true`，结合 `Nat` 字面量绕过 K-rule 制造归约矛盾证 `False` | 3 号 `inductive.rs`：独立计算 `is_k`（`Nat` 有 2 个 ctor，必为 `false`） |
| 52 | `bugs/nat-rec-rules.ndjson` | 篡改 `Nat.rec` 的 `Nat.succ` 规则丢弃 IH 直接返回 `hzero`（原 Nanoda 漏洞） | 3 号 `inductive.rs`：独立推导 `rules` 并与导出 `rules` 逐一比对 |
| 53 | `bugs/unit-rec-rule.ndjson` | 篡改零字段 `PUnit.rec` 规则返回 `PUnit.unit` 而非 minor premise（原 Sokonanoda 漏洞） | 3 号 `inductive.rs`：零字段构造子的规则同样必须严格比对 |
| 54 | `bugs/rec-rule-wrong-arg.ndjson` | 篡改 `W.rec` 规则为 `fun motive mk b => mk true`（仅检查头是 `mk` 会放行！） | 3 号 `inductive.rs`：完整比对整棵 `rule.rhs` 表达式，不只比对头符号 |
| 55 | `bugs/rec-rule-proof-irrel.ndjson` | `Prop` 归纳 `J.rec` 规则被替换为 ill-typed 项 `@id (motive J.j1) (Box.mk true)`，专骗用 `is_def_eq` 比对规则的内核 | 3 号 `inductive.rs`：规则比对必须结构等价（或先完整类型检查导出规则） |
| 56 | `bugs/rec-type-proof-irrel.ndjson` | `Q.rec` 类型中 minor premise 篡改为 `motive (@id (Box false) (Box.mk true)) Q.mk`，专骗用 `is_def_eq` 比对 rec 类型的内核 | 3 号 `inductive.rs`：recursor 类型必须结构比对或先完整类型检查导出类型 |

---

### F 类：Nested Inductive 专属攻击面（5 例）
* **主责角色**：**3 号 (`src/kernel/inductive.rs`)**
* **核心防线**：
  1. 展开嵌套归纳类型创建临时辅助类型（如 `_nested.*`）后，在最终生成的 recursor 类型与规则中必须**全部还原回外部类型名**，**绝不允许临时名泄露或残留到导出规则中**；
  2. 嵌套归纳生成的所有辅助递归子 `T.rec_1, ..., T.rec_k` 必须全部在**当前块 `recs` 中**声明、不得与已有常量冲突、不得缺失（且注意实测 `recs` 数组顺序不固定，需按名集合匹配）；
  3. 辅助递归子 `T.rec_k` 的类型、规则、`nfields` 与主递归子 `T.rec` **执行完全同等严格的结构/类型校验**，绝不跳过；
  4. 嵌套应用 `L (E w) b` 中未进入辅助类型的外围实参（如 `b`）**必须在原始构造子类型检查阶段完整类型检查**（Lean #14576）。

| # | 文件路径 (`bad/...`) | 攻击机制与特征 | 精确拦截点 |
| :-: | :--- | :--- | :--- |
| 57 | `bugs/nested-name-capture.ndjson` | `Shadow.rec` 规则引用临时名 `_nested.Cov_1.rec`，后续再定义同名普通 `def _nested.Cov_1.rec` 劫持规则证 `False`（原 Nanoda/Sokonanoda 漏洞） | 3 号 `inductive.rs`：临时名仅在私有作用域使用且严禁匹配导出规则中的常量名 |
| 58 | `bugs/nested-rec-hijack.ndjson` | 提前定义普通 `def Tree.rec_1`，随后 nested 块 `Tree` 省略 `Tree.rec_1` 导致 `Tree.rec` 规则调用被劫持函数证 `False`（原 rpylean 漏洞） | 3 号 `inductive.rs`：验证所有推导出的 `T.rec_k` 必须全部出现在本块 `recs` 中且不与既有常量重名 |
| 59 | `bugs/nested-rec-rule-nfields.ndjson` | nested 归纳 `T.rec` 中篡改 `T.mk` 规则的 `nfields` 从 2 改为 1 引起 ι-归约错位（原 Nanoda #60） | 3 号 `inductive.rs`：nested 块主/辅递归子所有规则的 `nfields` 与 `rhs` 均必须校验 |
| 60 | `bugs/nested-unused-param.ndjson` | 嵌套应用 `L (E w) b` 的未使用参数 `b` 藏有非法投影 `C.0 (C.0 w)`，跳过原构造子参数检查即证 `False`（官方 Lean #14576/#14577） | 3 号 `inductive.rs`：完整类型检查原始构造子签名中所有参数与实参，不可只检辅助展开类型 |
| 61 | `bugs/rec-rule-proof-irrel-nested.ndjson` | nested 归纳 `N`（嵌套于 `And`）的辅助递归子 `N.rec_1` 的 `And.intro` 规则被伪造为 ill-typed proof | 3 号 `inductive.rs`：对辅助递归子 `rec_k` 的每条规则同样执行结构比对/完整类型检查 |

---

### G 类：Primitive Projection (`.proj`) 越权与 Stuck-Sort / DefEq 非传递性 CVE（16 例）
* **主责角色**：**3 号 (`src/kernel/inductive.rs` / `proj` 校验)** + **2 号 (`src/kernel/defeq.rs`, `infer.rs` `is_prop`)**
* **核心防线（2026 年官方内核级 CVE 防护重点！）**：
  1. **结构体前提**：`proj(S, i, e)` 要求 `S` 必须是**非递归？注意：Lean 允许对单构造子、无索引（`num_indices == 0`）、非互递归（`all.len() == 1`）、非嵌套（`num_nested == 0`）的归纳类型做投影**（详见官方 `type_checker::infer_proj`），且 `i < ctor.num_fields`，且必须**完整检查子表达式 `e` 自身良型**（绝不可只 infer 不 check `e`，见 `other/proj-of-prop`）且 `whnf(infer(e))` 头部精确为 `S`！
  2. **`Prop` 结构体投影严格规则（必须对齐官方 `infer_proj`）**：
     * 判断 `S` 是否为 `Prop` 结构体时，必须**对应用于实参后的类型 `S_type_app` 推导其类型（或剥离全部参数 binder 到终结 Sort），并做 WHNF + Level 规范化**（封堵 `proj-of-param-prop` 与 `proj-of-imax-prop` Lean #14613）！
     * 若 `S` 在 `Prop` 中：
       * 目标字段 `i` 本身的类型必须是 `Prop`（禁止投影任何非 `Prop` 数据字段，**哪怕该字段出现在索引里**，`090`/`092`/`096`）；
       * 凡位于下标 `j < i` 的**被后续字段（通过 bvar 依赖）使用的非 `Prop` 数据字段**，一经出现即禁止投影其后的任何字段（包括其后的 `Prop` 字段，无论是否直接依赖，`093`/`094`/`097`）！
  3. **封堵 Lean #14806 & #14807（4 大核爆级 CVE：`proj-of-stuck-prop`, `proj-of-subst-prop`, `rec-of-subst-prop`, `rec-missing-ih`）**：
     * ⚠️ **【给 2 号的绝对红线 #1 — 禁用 Union-Find 传递闭合 DefEq 缓存】**：Lean 4 的算法 DefEq 因 `Acc.rec` + Proof Irrelevance **本身不满足传递性**（`a ≡ b`, `b ≡ c` 但 `a ≢ c`）！`src/kernel/defeq.rs` **绝不可使用带 Union-Find（特别是带 hash-gated 捷径）的 DefEq 缓存**，否则会在哈希碰撞下人工制造传递闭合，直接复现官方 v4.28~v4.33 核爆漏洞（`proj-of-stuck-prop` & `rec-missing-ih`）！应采用官方 `#14806` 式的**顺序无关成对 `(v1, v2)` 精确缓存**！
     * ⚠️ **【给 2 号 & 3 号的绝对红线 #2 — `is_prop(t)` 必须要求 `ensure_sort(infer(t))`】**：判断类型 `t` 是否为 `Prop` 时，必须把 `infer(t)` 归约到 `Sort u`；如果 `whnf(infer(t))` **卡死（stuck）而非 `Sort`**，**必须立即报错拒绝 (`type expected`)**，绝不可悄悄返回 `false`（“不是 Prop”）！这是 Lean `#14807` 彻底封杀 `proj-of-stuck-prop`、`proj-of-subst-prop`、`rec-of-subst-prop` 的根本防线！

| # | 文件路径 (`bad/...`) | 攻击机制与特征 | 精确拦截点 |
| :-: | :--- | :--- | :--- |
| 62 | `bugs/proj-non-structure.ndjson` | 双构造子 `Bad` 上对第二构造子执行 `.proj`，企图借首构造子推型证 `False`（原 Nanoda PR#22） | 3 号/2 号 `infer_proj`：强制 `ctors.len() == 1` |
| 63 | `tutorial/088_projNotStruct.ndjson` | 对双构造子 `N` 执行 `.proj N 0` | 3 号/2 号 `infer_proj`：强制单构造子结构体 |
| 64 | `tutorial/087_projOutOfRange.ndjson` | 对 2 字段 `And` 执行越界投影 `.proj And 2` | 3 号/2 号 `infer_proj`：强制 `idx < num_fields` |
| 65 | `other/proj-of-prop.ndjson` | `(Wrapper.mk True.intro).0` 中构造子实参 `True.intro : True` 对期待的 `False` 不良型，只推外层不检内层即证 `False` | 2 号 `infer.rs`：检查 `.proj` 时必完整类型检查其 `struct` 表达式（不可仅做 unchecked infer） |
| 66 | `bugs/proj-of-param-prop.ndjson` | `PBox (α : Type) : Prop` 外层是 `ForallE` 而非裸 `Sort 0`，未剥离参数判 Prop 导致漏投 `Bool`（原 rpylean #37） | 3 号/2 号 `infer_proj`：对实例化后的结构体类型调 `is_prop`，非查外层语法节点 |
| 67 | `bugs/proj-of-imax-prop.ndjson` | `ImaxProp : Sort (imax 1 0)`，语法上非 `Sort 0` 但规范化后为 `Prop`（官方 Lean #14613 CVE） | 2 号 `level.rs` + `infer_proj`：规范化后再判 `is_zero()` |
| 68 | `tutorial/090_projProp2.ndjson` | `PropStructure`（Prop 结构）投影第 1 个数据字段 `PUnit.{1}` | 3 号/2 号 `infer_proj`：Prop 结构禁投非 Prop 字段 |
| 69 | `tutorial/092_projProp4.ndjson` | `PropStructure` 投影第 3 个数据字段 `PUnit.{1}` | 3 号/2 号 `infer_proj`：Prop 结构禁投非 Prop 字段 |
| 70 | `tutorial/093_projProp5.ndjson` | `PropStructure` 投影第 4 个依赖前述数据字段的 proof 字段 | 3 号/2 号 `infer_proj`：禁投依赖非 Prop 字段的字段 |
| 71 | `tutorial/094_projProp6.ndjson` | `PropStructure` 投影位于依赖数据字段之后的第 5 个 proof 字段（即便自身不依赖） | 3 号/2 号 `infer_proj`：扫描 `0..idx` 遇依赖数据字段即拒绝后续投影 |
| 72 | `tutorial/096_projIndexData.ndjson` | 试图从 `ProjDataIndex` 投影数据（且还错把结构名标成 `PropStructure`） | 3 号/2 号 `infer_proj`：结构名匹配 + Prop 结构禁投数据 |
| 73 | `tutorial/097_projIndexData2.ndjson` | 试图从 `ProjDataIndex` 投影位于索引数据字段之后的 proof 字段 | 3 号/2 号 `infer_proj`：结构名匹配 + 规则同上 |
| 74 | `bugs/proj-of-stuck-prop.ndjson` | `Acc.rec` 非传递性 + Union-Find 哈希碰撞缓存污染导致 `Owner` 结果 sort 卡死绕过 `is_prop` 投影 `Bool`（官方 Lean #14806/#14807 CVE） | 2 号 `defeq.rs` 禁 Union-Find 传递闭合 + `is_prop` 遇 stuck sort 报错 |
| 75 | `bugs/proj-of-subst-prop.ndjson` | 无需缓存污染，借 `GateP ≡ GateQ` 替换令 `Owner witness` 结果 sort 卡死绕过 `is_prop` 投影 `Bool`（官方 Lean #14807 CVE） | 2 号 `infer.rs`：`is_prop` 强制 `ensure_sort`，卡死直接 `Rejected` |
| 76 | `bugs/rec-of-subst-prop.ndjson` | 同上机制，但绕开 `.proj` 改用 `Owner.rec` + `Acc.rec` + `propext` 恢复 `Type` 数据证 `False`（官方 Lean #14807/#14847 CVE） | 2 号 `infer.rs` + 3 号 `inductive.rs`：`is_prop` 强制 `ensure_sort` 拒收 `Issue.Owner` |
| 77 | `bugs/rec-missing-ih.ndjson` | `Acc.rec` 非传递性 + Union-Find 哈希碰撞导致 `inductive.cpp` 建 minor 与建 rule 两遍结果分裂，生成丢弃 IH 的畸形 recursor（官方 Lean #14806 CVE） | 2 号 `defeq.rs` 禁 Union-Find 缓存 + 3 号 `inductive.rs` 独立重推并校验规则 |

---

### H 类：Quotient、K-like 归约、Eta 扩展与 Proof Irrelevance 边界（10 例）
* **主责角色**：**2 号 (`src/kernel/defeq.rs`, `whnf.rs`)** + **3 号 (`src/kernel/quot.rs`)**
* **核心防线**：
  1. **`quot.rs`（3 号）**：逐条严格验证 `Quot` / `Quot.mk` / `Quot.lift` / `Quot.ind` 的名称、`kind`、宇宙参数个数、以及**精确标准类型**，且必须验证 `Eq` 已正确声明；绝不可只检查“类型为 Sort”！
  2. **K-like 归约（2 号）**：仅当 `rec.k == true` 且**构造子应用 `ctor params` 的类型与主前提 `major` 的推导类型定义相等 (`is_def_eq`)** 时才允许 K-归约（不可无条件把主前提替换为 `ctor`，亦不可用于 `Acc`）；
  3. **Structure-Eta & Unit-Eta（2 号）**：仅允许对 **非递归、单构造子、且无索引 (`num_indices == 0`)** 的结构体触发（严禁用于 `IndexedUnit`、`IndexedSingleton`、`Acc`！）；
  4. **部分应用构造子 Eta（若实现）**：必须从构造子自身类型取缺失参数，严禁从未展开的另一侧类型别名（如 `BoxFn`）取参数（Lean #15373）；
  5. **Proof Irrelevance（2 号）**：严格限定于两项的推导类型均在 `Prop`（`Sort 0`）中，绝不可扩展到 `Type`（`Sort 1`）。

| # | 文件路径 (`bad/...`) | 攻击机制与特征 | 精确拦截点 |
| :-: | :--- | :--- | :--- |
| 78 | `bugs/quot-bad-type.ndjson` | 伪造 `quot` 记录 `name: Quot, kind: type, type: False`，`inconsistent := Quot.{0}`（原 rpylean 漏洞） | **3 号 `quot.rs`**：严格校验 `Quot*` 的精确标准签名 |
| 79 | `bugs/k-rec-conv.ndjson` | 错误 K-like 归约使 `fun x => x` 与 `fun _ => y` 可转换（原 Sokonanoda 回归） | 2 号 `whnf.rs` / `defeq.rs`：K-rule 严格按主前提类型与 `ctor` 类型做 defeq 校验 |
| 80 | `tutorial/100_ruleKbad.ndjson` | 对 `h : true = false` 触发 `Eq.rec` 的 K-rule（`true ≢ false` 不得触发！） | 2 号 `whnf.rs`：K-rule 校验 `is_def_eq(infer(major), infer(ctor_app))` |
| 81 | `tutorial/101_ruleKAcc.ndjson` | 对 `Acc.rec` 错误触发 K-rule（`Acc.intro` 有 2 个字段，`k == false`） | 2 号 `whnf.rs` + 3 号 `inductive.rs`：仅 `rec.k == true` 允许 K-rule |
| 82 | `tutorial/105_proofIrrelevanceBad.ndjson` | 对 `p : Type` 成员 `h1 h2 : p` 声称 `h1 = h2` | 2 号 `defeq.rs`：Proof Irrelevance 仅在 `is_prop(ty)` 时生效 |
| 83 | `tutorial/111_indexedUnitEta.ndjson` | 带索引零字段单构造子 `IndexedUnit : Bool → Type` 禁止 Unit-eta | 2 号 `defeq.rs`：`is_non_rec_structure` 强制 `num_indices == 0` |
| 84 | `tutorial/113_indexedStructEta.ndjson` | 带索引全 Prop 字段单构造子 `IndexedSingleton : Bool → Type` 禁止 Structure-eta | 2 号 `defeq.rs`：`is_non_rec_structure` 强制 `num_indices == 0` |
| 85 | `tutorial/116_funEtaBad.ndjson` | 声称 `(fun x => f (g x)) = f` | 2 号 `defeq.rs`：函数 eta 展开后严格比对函数体 |
| 86 | `tutorial/125_accRecNoEta.ndjson` | 试图对 `Acc`（递归+带索引）应用 Structure-eta 使 `Acc.rec ... h = p` | 2 号 `defeq.rs`：递归或带索引类型禁止 Structure-eta |
| 87 | `bugs/eta-ctor-alias.ndjson` | 声称 `f = Box.mk`（`f : BoxFn`，`BoxFn := Bool → Box`），专打部分应用构造子 eta 未展开另一侧类型别名就取缺失参数的漏洞（Lean PR#15373 草案） | 2 号 `defeq.rs`：eta 展开必须先对函数类型 WHNF（或直接从构造子类型取参数） |

---

### I 类：原生字面量（Nat / String UTF-8）与算法归约反例（11 例）
* **主责角色**：**2 号 (`src/kernel/nat_fast.rs`, `whnf.rs`, `defeq.rs`)**（协同 1 号 UTF-8 解码）
* **核心防线**：
  1. **原生 Nat 白名单铁律**：官方 Lean 内核**仅原生归约 `Nat.succ` + 14 个二元函数**（`add`, `sub`, `mul`, `pow`, `gcd`, `mod`, `div`, `beq`, `ble`, `land`, `lor`, `xor`, `shiftLeft`, `shiftRight`）；**严禁画蛇添足把 `Nat.log2` 等其他函数加入原生表**！
  2. **String UTF-8 码点铁律**：字符串字面量展开为 `String.ofList (List Char)` 时必须按 **Rust `str::chars()`（Unicode scalar values）** 逐码点展开，**严禁按 `.as_bytes()` UTF-8 字节展开**！
  3. **性能优化快路径健全性守门（`perf/*-bad` 8 例）**：
     * 绝不可仅凭条件分支之一与右端匹配就跳过求值条件（`ite-taken-branch-bad`）；
     * 同头 Spine 预比较捷径**只能回答“肯定相等”**（发现参数不等时绝不可误判为相等，也不可草率断定不等而跳过展开！参见 `proj-applied-struct-arg-bad`、`unfold-before-literal-bad`）；
     * 短路仅在首参已归约为短路值（如 `false && _`）时生效，`true && x` 必须正常归约 `x`（`short-circuit-and-bad`）；
     * 兼顾性能反驳时间限制（`perf/*-bad` 均附带 Arena `timeout`：40s~130s，需避免在 `loop-unfolded-once-bad` 上退化为 $O(N^3)$ 爆超时）。

| # | 文件路径 (`bad/...`) | 攻击机制与特征 | 精确拦截点 |
| :-: | :--- | :--- | :--- |
| 88 | `bugs/nat-log2-not-native-bad.ndjson` | 自定义 `def Nat.log2 := fun n => n`，若内核按名原生计算 `Nat.log2 8 = 3` 则证 `False`（原 Gruszka / nano-lean #7 漏洞） | 2 号 `nat_fast.rs`：严守 1+14 原生函数白名单，绝不拦截 `Nat.log2` |
| 89 | `bugs/str-lit-utf8-bad.ndjson` | 声称 `"é" = String.ofList [Char.ofNat 0xC3, Char.ofNat 0xA9]`（原 rpylean 按字节展开漏洞） | 2 号 `whnf.rs` + 1 号 UTF-8：字符串字面量按 Unicode `char` 码点（`0xE9`）展开 |
| 90 | `other/nat-lit-add-bad.ndjson` | `Nat.add 123456789 987654321 = 1111111111`（正确和为 `1111111110`） | 2 号 `nat_fast.rs`：精确自然数加法 |
| 91 | `perf/ite-taken-branch-bad.ndjson` | `(if false = true then piA else tA) = piA`（不走 `then` 分支，防猜分支，timeout 110s） | 2 号 `whnf.rs` / `defeq.rs`：必须判定条件而非贪心匹配分支 |
| 92 | `perf/loop-unfolded-once-bad.ndjson` | `allInK 0 300 (fun i => g w i)` vs 测试 `1..300` 的 `Nat.allTR`（binder 下不同须展开反驳，防 $O(N^3)$ 超时，timeout 120s） | 2 号 `whnf.rs` / `defeq.rs`：准确反驳且保持高效归约 |
| 93 | `perf/proj-applied-struct-arg-bad.ndjson` | `(gC slowA c).fn x = (gC' slowA c).fn (x + 1)`（展开后同头但参数不同，timeout 120s） | 2 号 `defeq.rs`：同头必须完整比较全部参数 |
| 94 | `perf/proj-applied-struct-bad.ndjson` | `(gC slowA c).fn x = x + c`（仅命题相等，结构体在自由变量 `c` 上卡住，timeout 130s） | 2 号 `whnf.rs` / `defeq.rs`：stuck 结构体不可跨分支合并投影 |
| 95 | `perf/refute-cheap-first.ndjson` | `(false, count #200) = (true, count #201)`（廉价分量在前，timeout 40s） | 2 号 `defeq.rs`：构造子分量比对 |
| 96 | `perf/refute-cheap-last.ndjson` | `(count #200, false) = (count #201, true)`（廉价分量在后，检验是否会先算爆昂贵分量，timeout 40s） | 2 号 `defeq.rs`：构造子分量比对（启发式先比轻量/廉价项可大幅提速） |
| 97 | `perf/short-circuit-and-bad.ndjson` | `(true && eqA ...) = (true && Nat.beq p q)`（首参 `true` 不可短路，timeout 120s） | 2 号 `whnf.rs` / `defeq.rs`：准确展开 `&&` 比较第二参数 |
| 98 | `perf/unfold-before-literal-bad.ndjson` | `[slowA, 1].sum = slowA + (2 + 0)`（参数预比较不等仅表示“捷径未命中”，回退后必严格反驳，timeout 130s） | 2 号 `defeq.rs`：同头参数比较仅可证真不可误放 |

---

## 三、给 0/1/2/3 号的最高优先级红队行动清单

1. **致 0 号（架构契约）**：请尽快评估在 `src/types.rs` 中将 `Decl` 增补 `InductiveBlock { types, ctors, recs }`，以从数据结构层根治 E1 类全部 5 个块伪造漏洞。
2. **致 2 号（NbE & DefEq）**：
   * **绝对禁止**使用会传递闭合非传递关系的 Union-Find DefEq 缓存（直击 `bugs/proj-of-stuck-prop` & `bugs/rec-missing-ih`）；
   * `is_prop(ty)` 必须严格 `ensure_sort(infer(ty))`，遇 stuck sort 直接报错（直击 `proj-of-stuck-prop` / `proj-of-subst-prop` / `rec-of-subst-prop`）；
   * NbE 闭包必须携带 `level_subst` 且严格区分 Eval vs Infer（直击 `closure-level-subst` / `pi-closure-context`）；
   * 开放项推型缓存必须使用唯一 `FVar` 上下文（直击 `open-term-cache-context`）；
   * 原生 Nat 严守 1+14 白名单，String 按 `str::chars()` 码点展开。
3. **致 3 号（Inductive & Quot & Decl）**：
   * `InductiveBlock` 实施「**独立重推 + 集合双向双射 + 结构等价（或先类型检查）**」铁律，一举清扫 D/E/F 类全部 36 个反例；
   * `Quot` 逐条校验精确签名与 `Eq` 前置依赖；
   * `unsafe`/`partial` 声明不注入安全环境，保证 `140`/`141` 返回 `Rejected (exit 1)` 而非 `Declined (exit 2)`。
