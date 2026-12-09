# `fast-lean-kernel` 架构与方法全景手册 (`ARCHITECTURE_AND_METHODS.md`)

> **基准快照**：`origin/main @ b4d801d`（`src/` **71,231 LOC** / 31 个 `.rs` 文件 [`51,571` 生产 / `19,660` 内联单测] + `tests/` **43,952 LOC** / 26 个集成测试文件 + **640** Rust `#[test]` + `scripts/` **56** 个脚本 [`52 .py + 4 .sh`] + `bench_data/` **40** 个受控基线 + **6** 个直接 Cargo 依赖）  
> **安全边界**：类型检查内核 **0 `unsafe`**；全仓唯一 `unsafe` 位于文件加载边界单处只读 `Mmap::map`；释放配置启用 `opt-level = 3`、`lto = "fat"`、`codegen-units = 1`、`panic = "abort"`。  
> **双轨定位**：**轨道 A** 面向 [`arena.lean-lang.org`](https://arena.lean-lang.org/)（NDJSON v3.1.0 `--strict-arena`，已锁定 `rev = 33a5b6d7...` 并达成 `10/10 GO`）；**轨道 B** 面向 Goldbach / AI4S 生产级校验（`.olean`/`.olean.private`/`.olean.server` + `KProof (KPRF\x01)` + `--lazy-proofs` 流式回收 + `--serve-kproof` 常驻守护与 `--kproof-root` 沙箱 + `--allowed-axioms` 传递公理审计；详见 [`docs/GOLDBACH_INTEGRATION_GUIDE.md`](./GOLDBACH_INTEGRATION_GUIDE.md)）。

---

## 一、系统分层与源码实盘盘点（`src/` 31 文件 / 71,231 LOC）

| 子系统 | 核心文件 | 总 LOC（生产 / 内联单测） | 职责边界 |
| :--- | :--- | :---: | :--- |
| **共享冻结契约** | `src/types.rs`, `src/lib.rs` | `320` (`320` / `0`) | 16B `ExprHot`、`NameId`/`LevelId`/`ExprId`/`DeclId`、`CheckPolicy`、`KernelOutcome`、`KernelError` |
| **驻留与工作区** | `src/arena/{intern,scratch,mod}.rs` | `3,905` (`3,003` / `902`) | `GlobalArena` 线程安全只读驻留 + `ArenaCheckpoint`/`rollback`、worker 局部 `ScratchArena` 与可扩容 `GenMap` |
| **双前端与流式加载** | `src/parse/{ndjson,kproof,olean,olean_fast,olean_loader,olean_private,olean_lazy,equiv,mod}.rs` | `13,542` (`11,349` / `2,193`) | 零 `serde` `mmap` NDJSON 解析、`KPRF\x01` 流式解码（`MAX_PREALLOC_ELEMS = 65_536`, `DEFAULT_MAX_KPROOF_FILE_BYTES = 256 MiB`）、Lean 4 `.olean` 零拷贝 Compact Region 热路径（`#118`/`#280`）与 `.olean.private`/`.olean.server` 抗 TOCTOU 惰性加载（`#269`/`#278`） |
| **纯类型检查内核** | `src/kernel/{inductive,whnf,nbe_gc,decl,defeq,nat_fast,infer,level,expr_pool,mod,quot}.rs` | `46,626` (`31,910` / `14,716`) | 显式栈迭代 Lazy NbE（`whnf`/`infer`/`defeq`）、调用局部追踪式 NbE GC（`nbe_gc.rs` 含 `level_buf` 回收）、`u64`-limb 原生 `Nat`（`MAX_NAT_RESULT_BITS = 1 << 24`）、6 阶段归纳/嵌套归纳/递归器校验、商类型、拓扑与流式定理检查（Wave-A `#266`/`#267`/`#270` 已全面加固） |
| **并发 DAG 与缓存** | `src/sched/{session_cache,dag,weighted,mod}.rs` | `2,671` (`1,645` / `1,026`) | 依赖感知 `DeclDag`（含 `from_arena_range` 增量建图）、表达加权工作窃取调度、`MonotonicSessionCache`（含 `retain_below(&mut self)`） |
| **CLI 与常驻守护** | `src/main.rs`, `src/daemon.rs` | `4,167` (`3,344` / `823`) | CLI 参数解析、`.olean`/`.kproof` 编排、统一三路径字面量隐式公理闭包与 `--allowed-axioms` 审计、`--serve-kproof` 守护后端与 `--kproof-root` 路径沙箱（`#268`/`#272`） |

---

## 二、已落地核心方法与诚实性能定位

### 1. 已合入 `origin/main` 的架构级优化与加固
- **显式栈 Lazy NbE 与调用局部追踪式 GC（`#206`/`#270`/`#278`）**：
  - `NbeVal: Copy` 外部化冷 `BigUint`，`src/kernel/nbe_gc.rs`（775 LOC）在求值状态边界通过前缀写日志回收瞬时 NbE 节点、`big_nats` 与 `level_buf`；
  - 同机 48C A/B 实测（`m5_issue238_48c_cp08_vs_head_ab.json`，PR `#281`）证明该机制将 Arena 238 套件最大峰值 RSS 从 `7,992.4 MiB` 压降至 **`483.8 MiB`（`16.5×` 下降）**，其中 `magma-list-deep-n36` 下降 `385.6×`（`7.8 GiB → 20.7 MiB`）、`gf3-matrix-product` 下降 `162.8×` 同时提速 **`5.26×`**；
  - **诚实代价披露**：当活集逼近触发阈值时，`magma-list-pair-n21` 出现 4T 延迟退化 `4.40×`（`3.563s → 15.678s`），全集 4T 串行指令数增加 `+55.0%`；后续需引入基于回收后存活率的自适应 GC 触发阈值。
- **两阶段 `--lazy-proofs` 真证明校验与零漏检回收（`#172`/`#231`/`#235`/`#236`/`#267`/`#278`）**：
  - 逐波（24 MiB 预算）物化 `.olean`/`.olean.private`/`.olean.server` 定理体、完整核验后剥离回收；跨波次重导出定理保守重检，彻底消除 `safe_checked` 负差；
  - 48C Linux 4T 实测（`m5_cp08_olean_lazy_rss.json` @ `90810e7`）：`Init` `-47.1%`（`197.4 MiB`, `+71` 保守重检）、`Std` `-47.1%`（`282.1 MiB`, `+98`）、`Lean` `-60.4%`（`418.4 MiB`, `+115`），全部 `ACCEPTED`（代价为多波次 `+24.3%–+45.9%` 墙钟）。
- **`.olean` 零拷贝热路径、Goldbach 守护沙箱与 LLVM 23.1.1 PGO（`#118`/`#268`/`#173`）**：
  - `#280` 优化 `.olean` Compact Region 零拷贝解析并补齐畸形防护；
  - `#272` 落地 `--kproof-root <Dir>` 沙箱、`kproof_io` 清洗与统一三路径字面量隐式公理闭包；
  - `#281` 定位并修复 LLVM 23.1.1 PGO `-pgo-instr-select=false` 缺陷；实测证明 `cargo build --release --locked`（`lto = "fat"`）在混合负载上兼顾可移植性与竞争力，故 Arena YAML 保持纯 Cargo 构建。

### 2. 全球 Arena Top-10 方法学对标与诚实现状
| 排名 | 内核 | 语言 / 线程 | Mathlib 虚拟时间 (指令) | Mathlib 墙钟 / RSS | 核心技法 |
|---:|---|---|---:|---:|---|
| 1 | `alien` | CL / 1 | **56.6s** (339.7G) | 1.98m / 10.7 GB | 真 NbE + 免驱逐大堆缓存 |
| 2 | `nano-lean` | Rust / 4 | **62.4s** (374.7G) | 33.6s / 5.0 GB | Hash-Consed De Bruijn + 闭包 NbE + PGO |
| 3 | `gruszka` | Rust / 4 | **79.3s** (476.0G) | **24.9s / 1.9 GB** | Hash-Consed `Val`/`Env`/`Spine` NbE + 惰性证明块 + 命名空间块窃取 |
| 4 | `mathgraph` | Rust / 2 | **87.4s** (524.5G) | 76.6s / 4.6 GB | `sokonanoda` 健全性修复 + 深层 env 剪枝 |
| 6 | `rpylean` | RPython / 1 | **89.6s** (537.6G) | 62.3s / 4.1 GB | 元追踪 JIT 特化热递归子循环 |
| 7 | `pestka` | Aver→Rust / 4 | **4.15m** (1.5T) | 2.32m / 3.5 GB | 跨声明开变量规范化缓存 |
| 8 | `kefir` | Rust / 1 | **5.00m** (1.8T) | 4.25m / **2.5 GB** | 16 MiB 跨声明持久求值状态 + 固定覆盖缓存 |
| — | `official` | C++ / 1 | **33.7m** (12.1T) | 37.2m / 9.9 GB | 官方参考内核基线 |

- **当前真实瓶颈（详表见 [`docs/BENCHMARK_HISTORY.md`](./BENCHMARK_HISTORY.md)）**：
  1. 在同物理量 4T `instructions:u / 6e9` 对照（45 公共用例，缺 10 个外部大库）中，我们在 **Tiny 21 题**击败全部 10 家对手（`2.14×–137.91×` 几何平均）、在 **Heavy 17 题**稳胜 `official`/`nanoda`/`con-ron`，但仍落后 `pestka`..`nano-lean`（`0.19×–0.62×`）；
  2. 4 道重题主导差距：`magma-list-deep-n36`（`20.27s` 虚拟）、`grind-field-kernel-cancel`（`10.97s`）、`magma-list-pair-n21`（`7.34s`）与 `shared-subterm`（`0.84s`），外加 Windows 试测中的 `perf/magma-string-pair-n9` 120s 超时与 `cedar` 9.2 GiB 峰值；
  3. 下一阶段主攻 **`#171`（PR `#252`：值域 `is_def_eq_val`）**、自适应 NbE GC 与关联优化 PR（`#244`/`#255`/`#260`/`#261`/`#263`），以及 `#246`/`#247`/`#248`/`#249` 可审计收据与 TCB 隔离。

---

## 三、内核 14 维遥测指标契约

所有核心模块向 `CheckStats` / `--json` / `--profile-top N`（以及规划中的 `#246` 确定性 `Receipt v1`）逐步暴露以下 14 维计数，确保每项优化可观测、可证伪：
1. Per-Decl Top-K 慢声明榜（名、墙钟 ns、`whnf`/`defeq`/`infer` 次数、scratch 分配数）；
2. `MonotonicSessionCache` 分表统计（`whnf`/`infer`/`defeq` 各自 `tls_hits`/`rwlock_hits`/`misses`/`rejected_scratch`）；
3. `whnf` 漏斗（`already_whnf_fast` / 本地命中 / `eval` / `readback`）；
4. NbE 归约构成（`beta`/`zeta`/`delta`/`iota`/`quot`/`proj`/`nat_native` vs `nat_fallback`）；
5. NbE 浪费探针（`closed_memo_spine_splits`/`concat_spines`/`nbe_vals_alloc`/`eval_mid_readbacks` 与 `nbe_gc` 回收次数）；
6. `is_def_eq` 8 步漏斗（`ptr_eq`/`local_cache`/`rec_shortcut`/`proj_shortcut`/`structural`/`proof_irrel`/`p1_shortcircuit`/`eta`）；
7. `infer_type` 与 `is_prop` 快路径命中率；
8. `ExprPool` 替换风暴（`scratch_allocs`/`global_hits`/`instantiate_bvars`/`abstract_fvar`/`subst_levels`）；
9. `GenMap` 饱和与 75% 强制清零次数；
10. `LevelPool` 持久化锁与重放节点数；
11. `inductive.rs` `verified_anns_runs` 与 `proj_safety` 归约次数；
12. `WeightedSchedule` 续体命中、窃取次数、条件变量休眠与 worker 利用率；
13. `DagStats`（层数、最大宽度、关键路径）全量透出；
14. Worker `peak_scratch_bytes` 与 `shrink_events`。

---

## 四、5 个内核巨石文件零行为变更子模块拆分路线（Issue `#242`）

> **当前解锁状态（`origin/main @ b4d801d`）**：Wave-A 健全性 PR（`#272`/`#278`）、`#240`（`#279`）与 `#118`（`#280`）均已合入 `main`。因此 **`inductive.rs` 与 `decl.rs` 现已解除文件锁、可立即排期首拆**；`main.rs` 待 `#262`（`#246`）合入后拆分；`whnf.rs` 与 `defeq.rs` 与在途 PR `#252`（`#171`）协同拆分。

### 1. 巨石文件现状盘点（`origin/main @ b4d801d`，合计 33,721 LOC，占 `src/` 的 `47.3%`）

| 优先级 | 文件 | 总 LOC | 生产 / 单测 LOC | 函数数 | `clippy::too_many_arguments` | 已知清理项 | 当前锁状态 |
| :---: | :--- | ---: | :---: | ---: | :---: | :--- | :--- |
| **S1** | `src/kernel/inductive.rs` | **8,768** | `5,777` / `2,991` | 195 | **10 处** | `:3298` `#[cfg_attr(not(test), allow(dead_code))] fn strip_type_annotations` 仅测试调用，应迁入 `tests.rs` 或移除 | **已解锁**（建议首拆） |
| **S2** | `src/kernel/decl.rs` | **7,475** | `5,125` / `2,350` | 122 | **6 处** | 顺序检查、拓扑排序、并行 DAG、增量会话与流式惰性检查混排 | **已解锁**（Wave-A 已合入） |
| **S3** | `src/main.rs` | **3,535** | `2,822` / `713` | 73 | **2 处** (`:951`, `:1217`) | CLI/报告/公理审计/路径沙箱/守护后端耦合于单文件 | 待 PR `#262` (`#246`) 合入后 |
| **S4** | `src/kernel/whnf.rs` (+ `nbe_gc.rs`) | **8,096** (+775) | `5,266` / `2,830` | 106 | **2 处** (`:3193`, `:4930`) | PR `#252` 已提出 `whnf/{eval,fast_decl,readback,recursor,tests}.rs` 拆分 | 与 PR `#252` (`#171`) 协同 |
| **S5** | `src/kernel/defeq.rs` | **5,847** | `3,515` / `2,332` | 67 | `0` | PR `#252` 已提出 `defeq/{eta,heuristics,prop_fast,tests}.rs` 拆分 | 与 PR `#252` (`#171`) 协同 |

### 2. 逐文件零行为变更子模块切分方案（按 `b4d801d` 真实行号与符号边界）

1. **`src/kernel/inductive.rs` → `src/kernel/inductive/`（已解锁，首拆）**：
   - `mod.rs`：保留 `pub use` 重导出，保证外部 `crate::kernel::inductive::*` 公共签名 100% 不变；
   - `types.rs`（原 `L46–395`）：`StructureEtaInfo`、`InductiveMetadata`、`InductiveBlockRef`、`CtorAnalysis`、`PositivityError`、`ProjError`、`ProjSafetyCheck`；
   - `oracle.rs`（原 `L396–815`）：`InductiveOracle`、`ProjOracle`、`OracleStore`、`ProjOracleStore`、`EnvInductiveOracle`、`EnvProjOracle`、`SyntacticOracle`；
   - `expr_utils.rs`（原 `L816–1639`）：`level_is_zero_in`、`check_expr_level_params_closed_in`、`strip_mdata_in`、`unwrap_app_spine_in`、`has_const_occ_in`、`expr_strict_alpha_eq*`、`describe_first_diff`；
   - `positivity.rs`（原 `L1640–2789`）：`validate_inductive_block_structure`、`check_valid_ind_app_in`、`check_arg_positivity`、`check_ctor_positivity`、`can_elim_to_type_in`、`compute_is_k_in`、`build_and_verify_inductive_metadata_in`、`validate_recursor_metadata`（打包参数消除 3 处 `too_many_arguments`）；
   - `proj_safety.rs`（原 `L2790–3060`）：`validate_proj_safety`（打包参数消除 1 处 `too_many_arguments`）；
   - `annotations.rs`（原 `L3061–3529`）：`VerifiedTypeAnnotations`、`LazyTypeAnnotations`、`verify_identity_annotation`、`strip_type_annotations_with`、`abstract_fvars`；**同步清理 `:3298` 生产 `dead_code` 标注**（将 `strip_type_annotations` 迁入 `tests.rs` 或改由测试直调 `strip_type_annotations_with`）；
   - `nested.rs`（原 `L3530–4370`）：`NestedEntry`、`replace_nested_app_in_expr`、`restore_nested_rec*`、`compute_positive_params_for_block`；
   - `recursor.rs`（原 `L4371–5777`）：`check_inductive_block`、`find_or_push_nested`、`resolve_rec_target`、`check_inductive_block_stages_3_to_6`、`synthesize_expected_rec_ty_with_ih`、`synthesize_expected_rule_rhs_with_ih`（引入上下文结构体消除剩余 6 处 `too_many_arguments`）；
   - `tests.rs`（原 `L5778–8768`）：独立 `#[cfg(test)]` 单元测试文件。

2. **`src/kernel/decl.rs` → `src/kernel/decl/`（已解锁）**：
   - `mod.rs`（原 `L31–182`）：公开 `CheckConfig`/`CheckStats`/`SlowDeclSample` 与顶层 `check_*` 入口；
   - `sequential.rs`（原 `L183–591`）：顺序检查、`TopKTracker`、`WorkerSlot`；
   - `topo.rs`（原 `L592–1448`）：`topo_sort_olean_arena`、`topo_sort_arena_range_with_upgrades`、`validate_inductive_block_spans_range`；
   - `parallel_dag.rs`（原 `L1449–1692` + `L3621–5125`）：`execute_dag_parallel_into`、`execute_dag_with_upgrades`、`check_single_decl_parallel`、`check_inductive_span_parallel`、`check_compiler_partials_from`（引入 `DagExecCtx` 打包消除 6 处 `too_many_arguments`）；
   - `incremental.rs`（原 `L1693–2097`）：`IncrementalCheckSession`；
   - `streaming_lazy.rs`（原 `L2098–3620`）：`ElidedProofDepGraph`、`StreamingOleanSession`、`execute_materialized_theorem_dag`、`check_wave_theorem_cycles`；
   - `tests.rs`（原 `L5126–7475`）。

3. **`src/main.rs` → `src/cli/` + 瘦入口 `src/main.rs`（`< 200 LOC`，待 PR `#262` 后）**：
   - `src/cli/args.rs`（原 `L35–388`）：`CliArgs`、`RunMode`、`parse_args_from`、`build_search_path`；
   - `src/cli/report.rs`（原 `L389–705`）：`peak_rss_mib`、`RunReport`、`print_stats_stderr`、`format_json_report`（对接 `#246` `Receipt v1`）；
   - `src/cli/axiom_audit.rs`（原 `L706–1356`）：`AxiomAuditReport`、`LazyAxiomTracker`、`collect_transitive_axioms_core`、`enforce_kproof_compiler_axiom_gate`、`audit_axioms_with_lazy`（消除 `:951` 与 `:1217` 2 处 `too_many_arguments`）；
   - `src/cli/run_modes.rs`（原 `L1357–2045`）：`run_module_or_kproof_mode`、`check_ndjson_file_for_audit`；
   - `src/cli/daemon_backend.rs`（原 `L2046–2711`）：`KProofDaemonBackend`、`impl DaemonBackend`、`run_serve_kproof_mode`；
   - `src/main.rs`（原 `L2712–2822`）：仅保留 `main()` 分发与退出码映射；测试（原 `L2823–3535`）就近归位。

4. **`src/kernel/whnf.rs` → `src/kernel/whnf/`（与 PR `#252` 对齐）**：
   - `mod.rs`（原 `L32–167`, `L486–924`）：`NbeVal`/`NbeEnvFrame`/`NbeSpine` 与公开接口；
   - `fast_path.rs`（原 `L168–485`）：`is_already_whnf_fast`、`try_fast_beta_whnf*`、`is_body_head_guaranteed_whnf`；
   - `eval.rs`（原 `L925–3107`）：`WhnfFrame`、`EvalState`、`eval_to_val_inner` 主状态机；
   - `recursor.rs`（原 `L3108–3723`）：`try_reduce_recursor_with_major`、`try_structure_eta_recursor`、`try_k_like_reduction`；
   - `nat_ops.rs`（原 `L3724–4181`）：`eval_native_nat_binop_args` 与 `Nat` 值辅助函数；
   - `readback.rs`（原 `L4182–5266`）：`ReadbackScratch`、`readback_val*`、`finish_lam_pi_readback`、`instantiate_bvars_under_binder`、`expand_lit_str`；
   - `tests.rs`（原 `L5267–8096`），与 `src/kernel/nbe_gc.rs`（775L）并列。

5. **`src/kernel/defeq.rs` → `src/kernel/defeq/`（与 PR `#252` 对齐）**：
   - `mod.rs`（原 `L16–1433`）：`is_def_eq*`、`DefEqScratch`、`DefEqFrame`/`DefEqState`、`is_def_eq_loop`；
   - `prop_fast.rs`（原 `L1434–1547`）：`try_structural_fast_paths`、`is_prop_cached`、`instantiate_with_fwd_fvars`；
   - `heuristics.rs`（原 `L1548–3243`）：`try_rec_shortcut`、`step_proj_once`、`try_eval_native_nat_before_unfold`、`is_ground_value`、`delta_priority`、`build_*_pairs_cheap_first_into`、`try_lit_nat_vs_expr`；
   - `eta.rs`（原 `L3244–3515`）：`enter_lam_eta`、`check_struct_ctor_app`、`enter_structure_eta*`；
   - `tests.rs`（原 `L3516–5847`）。

### 3. 拆分阶段硬门禁（每拆 1 个文件独立 PR）
- 严禁在拆分 PR 中夹带任何语义、启发式或算法变更；
- 保持原有模块级 `pub` 符号重导出零破坏；
- 每笔拆分 PR 必须通过 `cargo fmt --check`、`cargo clippy --all-targets --locked -- -D warnings`、`cargo test --release --locked` 与本地 Arena 238 零回退回归（`98/98 bad`, `140/140 good`）。

---

## 五、`scripts/` 工具池治理与权威脚本矩阵（Issue `#242`）

Issue `#242` 审计全部 `77` 个脚本（`73 .py + 4 .sh`）的跨仓引用图后，**删除了 `21` 个在 CI、飞轮、活跃文档及核心脚本中零调用的冗余/孤儿碎片脚本**（含 4 个重复/虚荣渲染器、重复 Amdahl 缩放与单模块多线程脚本、重复波次/延迟/火焰图对比脚本、5 个与 `scripts/inspect_ndjson.py`/`scripts/profile_slowest.py` 重叠的 NDJSON 统计/解析碎片、孤儿 tier 对、重复 `.olean` 扫描器与历史 M0–M2 建单脚本），使 `scripts/` 净减至 **`56` 个文件（`52 .py + 4 .sh`，Python 脚本减少 `28.8%`）**。

> **关于 5 个已登记渲染器的保留说明**：`scripts/render_olean_vs_leck.py`（`#238`/`#243` 已升级为同口径 `.olean` PK 权威脚本）、`scripts/render_html_dashboard.py`（离线 HTML 指挥舱）、`scripts/render_release_card.py` 与 `scripts/render_demo2_dashboard.py`（由 `scripts/flywheel_run.py` 及历史飞轮/日志文档引用）、`scripts/render_bench_report.py`（由历史任务书/角色书引用）均被现有流水线或非本单修改范围的文档刚性引用，予以保留以保证 `scripts/check_repo_docs.py` `0 missing references`。后续若新增脚本，必须遵守 [`docs/agents/ROLE_0_LEAD.md`](./agents/ROLE_0_LEAD.md) 第 3.2 节一票否决门槛。

| 用途域 | 权威脚本（保留） |
| :--- | :--- |
| **CI 与仓卫生硬门禁** | `scripts/audit_repo_hygiene.py`, `scripts/check_repo_docs.py`, `scripts/verify_arena_yaml.py`, `scripts/validate_baselines_schema.py`, `scripts/run_scripts_selftest.py`, `scripts/run_mt_arena_matrix.py`, `scripts/check_tier_b_pr.py`, `scripts/check_release_readiness.py` |
| **Arena 语料与回归** | `scripts/run_arena_bench.py`, `scripts/profile_slowest.py`, `scripts/bench_diff.py`, `scripts/check_perf_budget.py`, `scripts/extract_perf_budget.py`, `scripts/compare_arena_leaderboard.py`, `scripts/ingest_arena_leaderboard.py`, `scripts/arena_manifest.py`, `scripts/check_arena_266_parity.py`, `scripts/audit_bad98_coverage.py`, `scripts/bench_7way_local.py` |
| **`.olean` / `KProof` / 守护** | `scripts/bench_olean_suite.py`, `scripts/bench_leck_baseline.py`, `scripts/render_olean_vs_leck.py`, `scripts/bench_init_matrix.py`, `scripts/render_lazy_rss_report.py`, `scripts/bench_goldbach_kproof.py`, `scripts/bench_kproof_daemon.py`, `scripts/check_kproof_axioms_report.py`, `scripts/inspect_kproof.py`, `scripts/audit_local_oleans.py`, `scripts/scan_olean_tree.py`, `scripts/analyze_olean_imports.py`, `scripts/inspect_olean_header.py`, `scripts/inspect_olean_region.py` |
| **NDJSON 排障与红队** | `scripts/inspect_ndjson.py`, `scripts/check_ndjson_refs.py`, `scripts/minimize_ndjson.py`, `scripts/mutate_ndjson.py`, `scripts/fuzz_ndjson_ci.py` |
| **飞轮、火焰图与运维** | `scripts/flywheel_run.py`, `scripts/update_bench_history.py`, `scripts/render_html_dashboard.py`, `scripts/render_release_card.py`, `scripts/render_demo2_dashboard.py`, `scripts/render_bench_report.py`, `scripts/export_flamegraph_summary.py`, `scripts/diff_flamegraph_summary.py`, `scripts/diff_microbench.py`, `scripts/pack_bench_bundle.py`, `scripts/pgo.sh`, `scripts/test_windows_pgo.sh`, `scripts/checkpoint_backup.sh`, `scripts/sync_to_spot.sh`, `scripts/sync_spot_dynamic.py`, `scripts/spot_phoenix.py`, `scripts/audit_issue_file_locks.py`, `scripts/gen_dispatch_brief.py` |
