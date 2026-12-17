# Sieve（原 `fast-lean-kernel`）Goldbach 生产接入与 `CheckLemma.lean` 对齐操作指南

> **适用对象**：Goldbach / AI4S 证明验证工程与 CI 集成团队。
>
> **对齐基线**：**Sieve v2（7-Crate 工作区主线）**——仓库地址 `https://github.com/goldbach-proofs-resources/sieve`（Cargo package 与编译产物二进制名现状仍保留 `fast-lean-kernel`，参见 [`docs/HANDOFF_ROADMAP.md`](./HANDOFF_ROADMAP.md) 与 [`docs/ARCHITECTURE_AND_METHODS.md`](./ARCHITECTURE_AND_METHODS.md)）。本文档严格逐字段对齐 v2 源码：
> - 内核与会话层：`crates/flk-ir/`（`GlobalArena` / `ArenaCheckpoint` / IR 类型）、`crates/flk-kernel/src/lib.rs`（统一单值域 `kernel_v2`、`V2Session`、`V2Transaction`、`V2Checkpoint`）、`crates/flk-builtins-audit/src/lib.rs`（`--verify-builtins` 规范内置原语审计）；
> - 前端与协议层：`crates/flk-frontend/src/daemon.rs`、`crates/flk-frontend/src/receipt.rs`、`crates/flk-frontend/src/snapshot.rs`、`crates/flk-frontend/src/parse/kproof.rs`、`crates/flk-frontend/src/parse/olean_loader.rs`、`crates/flk-frontend/src/parse/olean_lazy.rs`；
> - CLI 与沙箱层：`src/main.rs`（薄入口）→ `crates/flk-cli/src/lib.rs`、`crates/flk-cli/src/sandbox_linux.rs`；
> - 以及 Goldbach 侧 `CheckLemma.lean`（`namespace KProof` 线协议）。
>
> **生产就绪声明**：v2 已在 `main` 正式交付全部生产链路——统一单值域 `kernel_v2`（`V2Session` / `V2Transaction`）、零 `mmap` 有限界文件 I/O、`--olean` 全证明打通 `Init`/`Std`/`Lean`、`--lazy-proofs` 两阶段流式证明回收、`--serve-kproof` 常驻守护模式（含 `--kproof-root` 路径沙箱、Linux `--sandbox-dir` Landlock+seccomp 自沙箱、脱敏 `kproof_io`、`--allowed-axioms` 强制并入 `kproof_root_names`、字面量隐式公理闭包与 8 MiB 无换行丢弃上限）、`--verify-builtins` 44 项规范内置原语审计、`.flksnap` 无密钥完整性快照以及 `--json` Receipt v1 / `--receipt-out` / `--diff-receipt`。

---

## 一、架构总览与已合入能力矩阵

### 1.1 方案选型对比：`KPRF\x01` + `.olean` 直读 vs `lean4export` / `leanchecker`

Goldbach 证明验证场景的典型负载是**共享大型静态基座（`Mathlib` + `ResearchSupport.Defs`）+ 高频提交小型增量证明模块（单个 `Conjectures.Cuts.*` 引理）**。三种校验方案的核心差异如下：

| 维度 | `lean4export` (NDJSON) | 官方 C++ `leanchecker --fresh` | **Sieve**（二进制名 `fast-lean-kernel`，`.olean` 基座 + `KPRF\x01` / `--serve-kproof`） |
| :--- | :--- | :--- | :--- |
| **序列化载荷** | 将完整依赖闭包导出为文本 NDJSON（`docs/ARCHITECTURE_AND_METHODS.md` 记录 Mathlib 级底座导出可达 `6.2 GB` 文本） | 直接读取 `.olean`，但每轮进程冷启动需重放 C++ 指针区域并重建 `Environment` | **基座直读 `.olean` + `.olean.server` + `.olean.private`**（或通过 `.flksnap` 无密钥完整性快照热启动）；增量证明仅导出单模块二进制 `KPRF\x01` DAG（真实样本 `0.8–4.7 MB`） |
| **解码与校验开销** | 每轮重复扫描/解析 GB 级文本 | 单进程冷启动耗时与峰值工作集较高（详见[第 6.3 节](#63-已实测同口径-olean-核验对比官方-leanchecker---fresh)同口径对照） | **零 `serde`、零 `unsafe` 流式解码** `KPRF\x01`（`795 KB` 实测 `p50 = 8.78 ms`，`85.24 MB/s`）；支持**单次 CLI**、**`--lazy-proofs` 流式回收**与**`--serve-kproof` 常驻基座复用** |
| **独立性 (TCB)** | 独立验证器，但导出与解析成本过高 | 与 Lean 官方同源 C++ 内核，无异构独立审计（注：本文中官方 C++ 校验器统一称 `leanchecker`，`leck-kernel` 专指 `Goldbach-Proofs/leck`） | **纯 Rust 独立内核（v2 零 `mmap` / 零 `memmap2`）**：`flk-ir`、`flk-kernel`、`flk-builtins-audit`、`flk-frontend`、`flk-wasm` 均零 `unsafe`（所有文件读取均使用有界普通文件 I/O，彻底消除 `Mmap::map` 引发的 `SIGBUS` 风险；全仓 `unsafe` 仅严格隔离在 `crates/flk-ffi` 边界与 Linux `crates/flk-cli/src/sandbox_linux.rs` 系统调用），显式堆栈迭代 NbE |
| **并发与增量复用** | 单任务文本流 | 跨模块受限于冷启动 | 依赖感知 `DeclDag` + 工作窃取调度 + 统一单值域 **`V2Session` / `V2Transaction`**（RAII 事务回滚，支持增量 `check_delta_with_policy`、`verify_wave*` 与 `--verify-builtins` 增量监视表） |

### 1.2 与 Goldbach `CheckLemma.lean` 四阶段职责边界对齐

**Sieve**（二进制名 `fast-lean-kernel`）是纯内核类型检查器（不含 Lean Parser / Elaborator / Pretty-Printer），与 `CheckLemma.lean` 的 `verifyLoaded` 四阶段精确互补：

| `CheckLemma.lean` 阶段 | `CheckLemma.lean` 职责 | Sieve v2 主线对齐状态 |
| :--- | :--- | :--- |
| **1. KERNEL** | 在 `Mathlib + ResearchSupport.Defs` 上重放全部工程模块常量（并对 `sameTheorem` 重复方程引理做兼容处理） | **完全接管并加固**：基座通过 `.olean` + `.olean.server` + `.olean.private` 加载并核验；增量 `.kproof` 经 `load_kproof_overlay_daemon` + `merge_reexports_daemon` 合并（加载或合并失败原子回滚）。**分层安全策略（PR `#245` / `#234`）**：即使基座使用默认 `OleanLibrary` 策略，所有 `.kproof` 增量声明、重导出 `extra_theorems` 与升级基座定理均强制采用 `CheckPolicy::StrictArena`；跨包同签名但不同证明体的重导出定理**绝不静默跳过**，全部纳入环检测、严格类型校验与公理审计（见[第 2.3 节](#23-强制拒收规则与重导出对齐细节)） |
| **2. THEOREM** | 强制“一引理一文件”：检查目标模块必须声明与模块同名的定理 `mod` | **由 `CheckLemma.lean` 保留**：`KProofHeader` 解析并输出 `kproof_modules`（来自 `module` 字段），但不强制存在同名 `Theorem` |
| **3. AXIOMS** | 从目标定理 `mod` 执行 `walk` 传递公理闭包，禁止 `sorryAx` 与白名单外公理 | **已完全对齐（`#159` + `#234` + `#268` / PR `#272` 加固）**：单次 CLI 与 `--serve-kproof` 共享统一传递公理闭包引擎（含 `LitNat`/`LitStr`/`Nat.beq`/`Nat.ble` 隐式内核依赖）；`olean+kproof` 单次模式未指定根时自动从 `.kproof` 声明出发审计；守护模式启用 `--allowed-axioms` 时**强制并入全部 `kproof_root_names`**，客户端 `roots` 只能扩展而不可绕过（见[第 3.4 节](#34---allowed-axioms-与---check-axioms-of-传递公理闭包审计)与[第 4.4 节](#44-传递公理审计策略边界与安全隔离不变量)） |
| **4. STATEMENT** | 在仅含 `Mathlib + ResearchSupport.Defs` 的隔离环境中 Elaborate `recorded statement`，校验 `check`/`refute`/`reduce` 见证及 `reduceShape` 元命名空间过滤与 `ppExpr` 回读 | **必须由 `CheckLemma.lean` 保留**：涉及 Lean 前端语法解析、Elaboration 与元编程规则，属于内核外规范边界 |

### 1.3 三种生产运行模式总览（均已在 `main` 落地）

```mermaid
flowchart LR
    subgraph M1["模式一: 单次 CLI (--olean + --kproof)"]
        A1["冷加载 .olean/.olean.private 或 --snapshot-in"] --> A2["V2Session::from_arena 验证基座 (可选 --verify-builtins)"]
        A2 --> A3["load_kproof_overlay_daemon 叠加 .kproof"]
        A3 --> A4["StrictArena 增量核验 + 传递公理审计 + --json 输出"]
    end

    subgraph M2["模式二: 常驻守护 (--serve-kproof)"]
        B1["启动一次预加载并验证基座 .olean -> base_ckpt (可选 --sandbox-dir)"] --> B2["客户端 ping 探测就绪 (kproof-daemon-v1)"]
        B2 --> B3["接收 JSONL check 请求 (<= 1 MiB)"]
        B3 --> B4["叠加 .kproof + StrictArena 核验 + 传递公理/编译器公理/内置原语审计"]
        B4 --> B5["无条件 rollback_after_check() 还原 V2Session 与基座并回写单行 JSON"]
        B5 --> B3
    end

    subgraph M3["模式三: 流式惰性回收 (--olean + --lazy-proofs)"]
        C1["按 --wave-budget-mib 分波拓扑发现 (默认 32 MiB)"] --> C2["Phase A-C: 持久化签名/定义 + V2Session::verify_wave* 全量核验本波定理"]
        C2 --> C3["Phase D: 立即剥离已验定理证明体并回滚临时 Expr (RSS -47%~-60%)"]
        C3 --> C4["可选追加 --kproof (StrictArena) + LazyAxiomTracker 传递公理审计"]
    end
```

- **模式一（单次 CLI）**：适合 CI 一次性离线验卷或低频批处理，支持 `--olean`、`--snapshot-in` 与 `--kproof` 叠加，以及 `--verify-builtins`、`--receipt-out`、`--timing-sidecar-out`。
- **模式二（`--serve-kproof` 常驻守护，推荐用于高频 Goldbach 评审池与服务端验证）**：基座 `.olean`（或非 lazy `.flksnap` 快照）仅在启动时预加载并完整核验一次；后续每份 `.kproof` 提交通过 `stdin`/`stdout` JSONL 增量核验，请求结束后通过 `ReexportMergeDelta::restore_base` + `V2Session::rollback_delta` + `GlobalArena::rollback` 无条件回滚至基座检查点（嵌入式 Rust 调用方亦可使用 RAII 守卫 `V2Transaction`，未显式 `commit()` 时 `Drop` 自动回滚 `V2Session` 与 `GlobalArena`）。
- **模式三（`--lazy-proofs` 流式证明回收）**：适合低内存容器对全量 `Init`/`Std`/`Lean`/`Mathlib` `.olean`（或联合单次 `--kproof`）执行端到端全证明核验。注：`--lazy-proofs` 不可与 `--serve-kproof` 组合使用（`crates/flk-cli/src/lib.rs` 显式互斥；含 `LAZY_ELIDED_PROOFS` 标志的 `.flksnap` 快照同样被 `--serve-kproof` 拒收为 `SNAPSHOT_LAZY_UNSUPPORTED_IN_DAEMON`）。

---

## 二、`KPRF\x01` 二进制线协议与安全边界

`crates/flk-frontend/src/parse/kproof.rs` 实现了零 `serde`、零 `unsafe` 的流式解码器，线格式与 `CheckLemma.lean` 中的 `KProof.encodeModule` / `KProof.decodeModule` 逐字节对齐。

### 2.1 分段线格式布局（Bottom-Up Acyclic DAG）

整个文件按以下 **6 个固定分段**顺序编码；所有 `Name`、`Level`、`Expr` 均满足**底向上无环 DAG 不变量**（位置 `i` 仅允许引用索引 `< i` 的前置节点），解码完成后要求 `cursor.remaining() == 0`（严禁尾随字节）：

| 分段 | 编码结构 | 隐式根与 Tag 定义 |
| :--- | :--- | :--- |
| **1. Magic** | 固定 5 字节 | `b"KPRF\x01"`（`0x4B 0x50 0x52 0x46 0x01`，`version = 1`） |
| **2. Name DAG** | `n_names: var_u64`（须 `>= 1`）+ `n_names - 1` 条节点 | 索引 `0` 固定为 `Name::Anonymous`。<br>`tag = 1` (`Name::Str`): `parent: name_idx` + `len: var_u64` + UTF-8 bytes<br>`tag = 2` (`Name::Num`): `parent: name_idx` + `num: var_u64` |
| **3. Level DAG** | `n_levels: var_u64`（须 `>= 1`）+ `n_levels - 1` 条节点 | 索引 `0` 固定为 `Level::Zero`。<br>`tag = 1` (`Succ`): `u: level_idx`<br>`tag = 2` (`Max`): `u, v: level_idx`<br>`tag = 3` (`IMax`): `u, v: level_idx`<br>`tag = 4` (`Param`): `name: name_idx` |
| **4. Expr DAG** | `n_exprs: var_u64` + `n_exprs` 条节点 | `0` `BVar(idx: var_u32)`；`1` `Sort(u: level_idx)`；`2` `Const(name: name_idx, levels: [level_idx])`；`3` `App(fn, arg: expr_idx)`；`4` `Lam(name, ty, body, bi: u8)`；`5` `ForallE(name, ty, body, bi: u8)`；`6` `LetE(name, ty, val, body, non_dep: bool)`；`7` `LitNat(big_nat: LEB128)`；`8` `LitStr(str)`；`9` `Proj(type_name: name_idx, idx: var_u32, struct: expr_idx)`。<br>`bi` 仅允许 `0..=3`（`Default`/`Implicit`/`StrictImplicit`/`InstImplicit`），`non_dep` 仅允许 `0`/`1` |
| **5. Module Header** | `module: name_idx` + `extras: [name_idx]` | 模块全名与辅助非主定理常量列表（对应 `KProofHeader`） |
| **6. ConstantInfo 表** | `n_consts: var_u64` + `n_consts` 条声明 | 公共头：`ctag: u8` + `name: name_idx` + `level_params: [name_idx]` + `ty: expr_idx`。<br>`0` `Theorem(val, all)`；`1` `Definition(val, htag: 0|1|2, hval: var_u64, safety: 0|1|2, all)`；`2` `Opaque(val, is_unsafe: bool, all)`；`3` `Axiom(is_unsafe: bool)`；`4` `Inductive(num_params, num_indices, all, ctors, num_nested, is_rec, is_unsafe, is_reflexive)`；`5` `Constructor(indep_ind, cidx, num_params, num_fields, is_unsafe)`；`6` `Recursor(all, num_params, num_indices, num_motives, num_minors, rules[(ctor, nfields, rhs)], k, is_unsafe)` |

> **归纳块重组规则**：若 `.kproof` 中包含 `Inductive`/`Constructor`/`Recursor`（且可能因 Lean `SMap` 哈希桶序而交错乱序），`crates/flk-frontend/src/parse/kproof.rs` 的 `append_decls_with_inductive_blocks` 会自动按互归纳主类型 `ind.all[0]` 聚合为原子 `InductiveBlockSpan`，并按 `ind.all` 与 `ctor.cidx` 排序入库；随后经 `topo_sort_olean_arena` 或增量 `topo_sort_arena_range_with_upgrades` 恢复声明间拓扑序。

### 2.2 安全边界常量表（严格对齐 `crates/flk-frontend/src/parse/kproof.rs` 与 `crates/flk-frontend/src/daemon.rs`）

| 常量 / 规则名 | 源码定义 | `CheckLemma.lean` 对照 | 触发超限错误码 | 作用域说明 |
| :--- | :--- | :--- | :--- | :--- |
| `KPROOF_MAGIC` | `b"KPRF\x01"`（5 字节） | `magic` (`"KPRF".toUTF8.push 1`) | `kproof_magic` | 文件魔数与协议版本号 `1` |
| `DEFAULT_MAX_KPROOF_FILE_BYTES` | `256 * 1024 * 1024`（256 MiB，PR `#264` + `#278`） | — | `kproof_limit` / `kproof_io` | 经 `open_regular_kproof_file` 非阻塞打开（Linux x86_64/aarch64 `O_PATH`+`fstat`+`/proc/self/fd`，其余 Unix `O_NONBLOCK`），拒收目录/FIFO/socket/`/dev/zero`（`kproof_io`），并通过 `take(max_bytes + 1)` 防止读取期间膨胀突破 256 MiB（`kproof_limit`）；加载/合并失败自动回滚 `arena` |
| `MAX_NAMES` | `2_000_000` | `maxNames := 2000000` | `kproof_limit` | 单包 Name DAG 条目上限（含索引 0） |
| `MAX_LEVELS` | `500_000` | `maxLevels := 500000` | `kproof_limit` | 单包 Level DAG 条目上限（含索引 0） |
| `MAX_EXPRS` | `50_000_000` | `maxExprs := 50000000` | `kproof_limit` | 单包 Expr DAG 节点上限 |
| `MAX_CONSTANTS` | `200_000` | `maxConstants := 200000` | `kproof_limit` | 单包声明（`ConstantInfo`）条目上限 |
| `MAX_LIST_LEN` | `100_000` | `maxListLen := 100000` | `kproof_limit` | `const levels`、`extras`、`level_params`、`all`、`ctors`、`recursor rules` 列表长度上限 |
| `MAX_STR_BYTES` | `4 * 1024 * 1024`（`4,194,304` B） | `maxStrBytes := 4194304` | `kproof_limit` | 单条 `Name::Str` 或 `Expr::LitStr` 的 UTF-8 字节上限 |
| `MAX_BIGNAT_BYTES` | `65_536`（64 KiB） | `readVarNatBounded bs 65536` | `kproof_overflow` | `Expr::LitNat` 超大自然数 LEB128 编码字节上限 |
| `MAX_PREALLOC_ELEMS` | `65_536`（PR `#264`） | — | — | `capped_prealloc` 按剩余字节与 65,536 双重封顶初始 `Vec` 预分配，防畸形截断头触发 OOM 尖刺 |
| `MAX_GLOBAL_EXPR_SPACE` | `0x8000_0000`（`2^31`） | — | `kproof_limit` | `GlobalArena` 全局 `ExprId` 上限（保留 bit 31 `SCRATCH_EXPR_BIT`） |
| LEB128 `u64` / `u32` | 最多 10 字节（第 10 字节 `low <= 1`） | `readVarNatBounded bs 10` | `kproof_overflow` | 所有计数、索引、`Name::Num`、`BVar`、`Proj::idx`、`Regular(height)` 字段 |
| `MAX_REQUEST_LINE_BYTES` | `1024 * 1024`（1 MiB，`crates/flk-frontend/src/daemon.rs`） | — | `outcome: "error"` (`exit_code: 2`) | `--serve-kproof` 单行 JSONL 请求上限（不含 `\n`，可选 `\r` 计入上限）；超过 1 MiB 但未超 8 MiB 丢弃上限时排空并恢复 |
| `MAX_OVERSIZED_LINE_DISCARD_BYTES` | `8 * 1024 * 1024`（8 MiB，`crates/flk-frontend/src/daemon.rs`） | — | `io::ErrorKind::InvalidData`（进程 exit `2`） | 超长无换行字节流最大丢弃字节数；超过 8 MiB 仍未见 `\n` 立即中止读取退出，防止无限无换行流造成 CPU DoS |

### 2.3 强制拒收规则与重导出对齐细节

1. **拒收 `FVar` / `MVar` / `MData`**：
   - **导出端（`CheckLemma.lean`）**：`stripTopMData` 剥离显式表达式节点外层 `.mdata`；`internLevel` 遇到 `.mvar` 报错 `"level contains metavariable"`；`internExpr` 遇到 `.fvar`、`.mvar` 或未剥除的 `.mdata` 报错拒导出。
   - **解码端（`crates/flk-frontend/src/parse/kproof.rs`）**：Expr 表仅合法接收 `tag = 0..=9`；任何 `tag >= 10`（含任何编码的 `FVar`/`MVar`/`MData`）立即以 `kproof_format` 拒收（`"invalid or unsupported expr tag ... (fvar/mvar/mdata rejected)"`）。注：`.olean` 路径允许核内透明处理 `MData`，但 `.kproof` 线协议严格拒收。
2. **拒收 `quotInfo`（`ctag = 7`）**：
   - **导出端（`CheckLemma.lean`）**：`encodeConstant` 遇到 `.quotInfo` 报错 `"quotient primitive ... cannot be declared in a user module"`。
   - **解码端（`crates/flk-frontend/src/parse/kproof.rs`）**：Constant 表遇到 `ctag = 7` 立即以 `kproof_format` 拒收（`"quotient primitive ... cannot be declared in a kproof module"`）。商类型原语（`Quot` / `Quot.mk` / `Quot.lift` / `Quot.ind`）必须由底层 `Init` `.olean` 基座提供，禁止用户证明模块重声明。
3. **跨包重导出与 `sameTheorem` 对齐**：
   - **单 `.kproof` 内重名**：解析阶段即以 `kproof_format` 拒收（`duplicate module constant ...`）。
   - **跨 `.olean` 基座与 `.kproof` 叠加（`merge_reexports` / `merge_reexports_daemon`）**：
     - **证明体完全一致的重导出定理/公理**（或基座已有定理涵盖增量公理）：无痛去重，不修改基座槽位。
     - **同签名（`level_params` 与 `ty` 相同）但证明体（`val`）不同的重导出定理**（例如 Lean 方程引理副本）：不再报错 `DUP_DECL`，也**绝不静默跳过**——进入 `ReexportMergeDelta::extra_theorems`，由内核独立执行循环依赖检查（`check_reexport_and_upgrade_cycles`）、`StrictArena` 全量类型校验与传递公理审计！
     - **基座 Prop `Axiom` 被增量 `.kproof` 升级为同签名 `Theorem`**：守护模式下记录至 `upgraded_base_undo`，经头部校验、环检测与 `V2Session::check_delta_with_policy` 拓扑交错校验，请求结束后精确回滚还原。
     - **不兼容重复声明**（签名冲突、非定理重定义、或同一增量内不同证明体重复）：拒收为 `olean_duplicate_constant`。
4. **`Name::Num` 编码位宽差异**：`CheckLemma.lean` 的 `decodeModule` 对 `Name::Num` 调用 `readBigNat`，而 `crates/flk-frontend/src/parse/kproof.rs` 使用 `read_var_u64()`（要求数字名称分段 `<= u64::MAX`）。

---

## 三、单次 CLI 与流式模式实操手册

### 3.1 二进制构建与前置体检

在仓库根目录执行锁定版本发布构建（`Cargo.toml` 已配置 `opt-level = 3`、`lto = "fat"`、`codegen-units = 1`、`panic = "abort"`）：

```bash
cargo build --release --locked
```

接入 `.olean` 基座与 `.kproof` 语料前，建议在 CI 前置步骤运行两个只读离线审计脚本：

```bash
# 1. 只读体检本地 .olean/.olean.private/.olean.server 头部与工具链一致性（git_hash 混用或损坏头均 exit 1）
python3 scripts/audit_local_oleans.py --root "$LEAN_INIT_LIB" --strict

# 2. 离线头审计单个或目录下全部 *.kproof（校验 KPRF\x01、version==1、1 <= n_names <= 2_000_000、字节数与 SHA-256）
python3 scripts/inspect_kproof.py --strict --json path/to/kproof_dir
```

`scripts/inspect_kproof.py --json` 输出包含 `summary`（`total`, `ok`, `failed`, `total_bytes`, `total_names`）与逐文件 `files[]`（`path`, `bytes`, `sha256`, `ok`, `error`, `version`, `n_names`），可直接写入构建产物元数据账本。

### 3.2 CLI 参数全集与互斥规则（核对 `crates/flk-cli/src/lib.rs`）

| 选项 | 适用模式 | 默认值与行为 |
| :--- | :--- | :--- |
| `[FILE.ndjson]` | NDJSON | 位置参数（若省略且无 `--olean`/`--kproof`/`--serve-kproof`/`--snapshot-in`，回退 `$IN` 或 `stdin`） |
| `--olean <Module>` | 单次 / 守护 / 惰性 | 可重复（亦支持 `--olean=<Mod>`）；加载完整导入闭包（默认含 `.olean.server` 与 `.olean.private`） |
| `--kproof <File>` | 单次 / 惰性 | 可重复（亦支持 `--kproof=<File>`）；可与 `--olean`、`--snapshot-in` 及 `--lazy-proofs` 叠加 |
| `--serve-kproof` | 常驻守护 | 启动 `stdin`/`stdout` JSONL 常驻守护服务；可与 `--olean` 或非 lazy `--snapshot-in` 组合预热基座 |
| `-j, --threads <N>` | 全部 | `0` = 自动探测全部逻辑核（NDJSON 默认 `1`，`--olean`/`--kproof`/`--serve-kproof` 默认 `0`；守护模式钳位到 `1..=hw_threads`） |
| `--lean-path <Dir>` | `--olean` / `--verify-snapshot-inputs` | 可重复，支持 `:`（Unix）或 `;`（跨平台）分隔；**仅当未传任何 `--lean-path` 时才回退 `LEAN_PATH` 与 `LEAN_INIT_LIB`** |
| `--kproof-root <Dir>` | 仅 `--serve-kproof` | 可重复（亦支持 `--kproof-root=<Dir>`）；守护请求 `kproof` 路径沙箱根目录，启动时规范化并校验为存在目录（不可为空、纯空白或含 NUL 字节） |
| `--sandbox-dir <Dir>` | 仅 Linux | 启用 `crates/flk-cli/src/sandbox_linux.rs` 的 Linux Landlock + seccomp 自沙箱（在基座预热完成、进入 `serve_stdio` 前施加） |
| `--public-only` | `--olean` 相关 | 仅加载公共 `.olean`，跳过 `.olean.private` 证明体（**生产完整证明验算不应开启**） |
| `--lazy-proofs` | `--olean`（可选 `+ --kproof`） | 按拓扑波次流式解码 `.olean`，每波经 `V2Session::verify_wave*` 全量核验定理证明后立即剥离证明体并回滚临时表达式 |
| `--wave-budget-mib <N>` | 仅 `--lazy-proofs` | 每波 `.olean` 字节预算（MiB），默认 `32`（须 `>= 1` 且不溢出字节数） |
| `--strict-arena` / `--allow-unsafe` | 全部 | 覆盖默认基座策略（纯 `.kproof`/NDJSON 默认 `StrictArena`；含 `--olean` 时基座默认 `OleanLibrary`，但 `.kproof` 增量始终强制 `StrictArena`） |
| `--verify-builtins` | 全部核验模式 | 启用 `crates/flk-builtins-audit/src/lib.rs` 审计 44 个规范 Lean 4 内置原语（`CANONICAL_BUILTIN_NAMES`）与伴随原语的签名/安全级固定及符号归约；**生产强烈推荐默认开启**（守护模式下启动审计一次，并通过 `BuiltinsPinWatchlist` 仅在增量触及受监控原语时增量复审） |
| `--snapshot-out <Path>` / `--snapshot-in <Path>` / `--verify-snapshot-inputs` | 快照模式 | 写出/加载 `FLKSNAP\x01` 二进制基座快照（`crates/flk-frontend/src/snapshot.rs`）；**仅提供无密钥 SHA-256 分条 + TOC Merkle 根完整性校验（非加密认证/非签名防篡改）**；`--snapshot-in` 在 Receipt v1 中强制标记 `snapshot_loaded_base` 污点（`verdict: "tainted_verified"`）；`--verify-snapshot-inputs` 结合 `--lean-path` 复算原始 `.olean` 文件 SHA-256（缺失/漂移报 `SNAPSHOT_INPUT_MISSING` / `SNAPSHOT_INPUT_DRIFT`） |
| `--allowed-axioms <List>` | 全部 | 逗号分隔公理白名单（可重复、去重、裁剪空格；传空串 `--allowed-axioms=` 禁止一切公理） |
| `--check-axioms-of <Decl>` | 全部 | 指定传递公理闭包审计的目标声明根（可重复；支持 `--check-axioms-of=<Decl>`） |
| `--stats` | 全部 | 将分段耗时 / 内存 / 缓存 / 守护生命周期统计输出至 **`stderr`** |
| `--json` | 非守护模式 | 将单行 RFC 8259 JSON 汇总（含 `schema_version: 1`、`runs[0]` 与确定性 `receipt`）输出至 **`stdout`**（守护模式 `stdout` 恒为 JSONL） |
| `--receipt-out <Path>` / `--timing-sidecar-out <Path>` | 非守护核验模式 | 原子落盘无计时噪声的确定性 Receipt v1 JSON 及独立的计时/RSS 遥测 sidecar（不可用于 `--serve-kproof`） |
| `--diff-receipt <BASE> <HEAD>` / `--no-regressions` | 离线回执对比 | 对比两份 Receipt v1 JSON（不可与核验选项混用）；启用 `--no-regressions` 时发现 TierA 信任回退返回 exit `1` |
| `--kernel-v2` | 兼容占位 | v2 已成为唯一内核，该参数保留为兼容 no-op |

> **严格 CLI 互斥约束（违反即向 `stderr` 打印 `error: ...` 并返回 exit `2`）**：
> - `--olean`、`--kproof`、`--serve-kproof`、`--lazy-proofs`、`--snapshot-in` 均不可与位置参数 `FILE.ndjson` 混用；
> - **`--serve-kproof` 严禁与 `--kproof` 混用**（报错：`cannot combine --serve-kproof with --kproof; pass kproof paths via stdin JSONL`）；
> - **`--serve-kproof` 严禁与 `--lazy-proofs`、`--receipt-out`、`--timing-sidecar-out`、`--snapshot-out` 混用**；带 `LAZY_ELIDED_PROOFS` 标志的 `.flksnap` 快照亦不可用于 `--serve-kproof`（报 `SNAPSHOT_LAZY_UNSUPPORTED_IN_DAEMON`）；
> - **`--kproof-root` 必须与 `--serve-kproof` 同用**（`--kproof-root requires --serve-kproof`），且每个参数必须指向已存在的非空目录；
> - `--lazy-proofs` 必须至少指定一个 `--olean`，且不可与 `--public-only` 混用；`--wave-budget-mib` 必须与 `--lazy-proofs` 同用；
> - `--diff-receipt` 不可与任何核验参数混用；`--no-regressions` 必须与 `--diff-receipt` 同用。

### 3.3 单次 CLI 与流式 `--lazy-proofs` 生产命令模板

#### 场景 A：纯 `.kproof` 单/多包核验

```bash
# 单包核验（默认策略 strict_arena）
./target/release/fast-lean-kernel \
  --kproof path/to/leaf.kproof \
  --allowed-axioms propext,Classical.choice,Quot.sound \
  -j 0 --stats --json

# 多包叠加核验（支持重复 --kproof，自动重建拓扑序并合并重导出）
./target/release/fast-lean-kernel \
  --kproof path/to/base.kproof \
  --kproof path/to/leaf.kproof \
  --allowed-axioms propext,Classical.choice,Quot.sound \
  --check-axioms-of Conjectures.Cuts.Task0001 \
  --stats --json
```

#### 场景 B：联合 `--olean`（多根 Lake `--lean-path`）+ `--kproof` 单次核验

> **防踩坑提示**：一旦传入了 `--lean-path`，程序将**不再**自动回退读取 `LEAN_INIT_LIB` 环境变量，必须把 `$(lean --print-prefix)/lib/lean` 与 Lake `LEAN_PATH` 一并拼入。

```bash
# 在 Goldbach lean/ 工程目录中获取 Lake 搜索路径，并显式补齐 Lean sysroot lib/lean
GOLD_LEAN_PATH="$(cd /path/to/goldbach/lean && lake env printenv LEAN_PATH)"
LEAN_SYS_LIB="$(lean --print-prefix)/lib/lean"

# 联合核验基座 .olean（默认加载 .olean.server/.olean.private）+ 目标 .kproof
# 注意：基座按 OleanLibrary 核验，.kproof 增量强制按 StrictArena 核验；
# 联合模式下未传 --check-axioms-of 时，--allowed-axioms 自动仅从 .kproof 声明集合执行传递闭包审计
./target/release/fast-lean-kernel \
  --olean Mathlib \
  --olean ResearchSupport.Defs \
  --lean-path "${GOLD_LEAN_PATH}:${LEAN_SYS_LIB}" \
  --kproof path/to/Conjectures.Cuts.Task0001.kproof \
  --allowed-axioms propext,Classical.choice,Quot.sound \
  --check-axioms-of Conjectures.Cuts.Task0001 \
  -j 8 --stats --json
```

#### 场景 C：低内存容器流式 `--lazy-proofs` 核验（已合入 `#172` / PR `#231`）

```bash
# 对全量基座（或基座 + 单次 .kproof）启用两阶段流式证明回收，默认波次预算 32 MiB（可调为 24 MiB）
./target/release/fast-lean-kernel \
  --olean Mathlib \
  --olean ResearchSupport.Defs \
  --lean-path "${GOLD_LEAN_PATH}:${LEAN_SYS_LIB}" \
  --lazy-proofs --wave-budget-mib 24 \
  --kproof path/to/Conjectures.Cuts.Task0001.kproof \
  --allowed-axioms propext,Classical.choice,Quot.sound \
  --check-axioms-of Conjectures.Cuts.Task0001 \
  -j 4 --stats --json
```

> `--lazy-proofs` 模式下内置 `LazyAxiomTracker`：在 Phase-D 剥离每波已验定理证明体之前，自动记录被剥离定理的声明依赖边，保证后续 `--allowed-axioms` / `--check-axioms-of` 与编译器公理门禁的传递闭包审计结果与急加载模式完全一致。

### 3.4 `--allowed-axioms`、`--check-axioms-of` 与 `--verify-builtins` 审计

`crates/flk-cli/src/lib.rs` 实现了显式双工作栈 $O(V+E)$ 传递公理闭包审计（对齐 Lean `#print axioms` 与 `CheckLemma.lean` `walk`），并配合 `crates/flk-builtins-audit/src/lib.rs` 提供规范内置原语审计：

- **标准 Goldbach 白名单**：
  ```bash
  --allowed-axioms propext,Classical.choice,Quot.sound
  ```
- **传参规则**：`--allowed-axioms` 支持重复传参、自动逗号拆分、去重并裁剪首尾空格；传空串（`--allowed-axioms=` 或 `--allowed-axioms ""`）表示**禁止任何公理**。`--check-axioms-of <Decl>` 支持重复传参指定多个目标声明。
- **审计根选择规则（单次模式 `audit_axioms_with_lazy`）**：
  1. 若传入了 `--check-axioms-of <Decl>`：严格仅从指定声明集合出发求传递公理闭包；任一声明不存在则拒收 `UNKNOWN_DECL`（exit `1`）。
  2. 若未传 `--check-axioms-of` 且处于 **`olean+kproof` 联合模式**：自动以全部 `.kproof` 引入的声明（`kproof_root_names`）作为审计根，**不扫描基座 `.olean` 中未被目标证明引用的公理**（`Init`/`Mathlib` 自带的未引用 `sorryAx` 不会触发误报）。
  3. 若未传 `--check-axioms-of` 且处于纯 `olean` / `kproof` / `ndjson` 模式：扫描整个 `GlobalArena` 全部声明。
- **遍历完备性与隐式内核依赖闭包（PR `#272` / `#268`）**：单次 CLI 与守护模式共享统一的 `collect_transitive_axioms_core` + `drain_expr_stack` 引擎，覆盖 `Decl::{Axiom, Theorem (+ extra_theorems), Definition, Opaque, Quot, Inductive (ty + all 互归纳兄弟 + ctors), Constructor (ty + indep_ind), Recursor (ty + all + rules.rhs)}` 及全部表达式子节点（含未使用的 `LetE` 绑定、`Proj` 结构体与 `MData`），并且自动并入以下**隐式内核依赖**：
  - `ExprTag::LitNat` → `Nat`、`Nat.zero`、`Nat.succ`；
  - `ExprTag::LitStr` → `String`、`String.ofList`、`String.mk`、`List`、`List.nil`、`List.cons`、`Char`、`Char.ofNat`、`Nat`、`Nat.zero`、`Nat.succ`；
  - `Nat.beq` / `Nat.ble` → `Bool`、`Bool.true`、`Bool.false`；
  同时在 `--lazy-proofs` 下自动豁免已剥离降级的已验定理槽位、转而沿 `LazyAxiomTracker::stripped_val_deps` 继续展开，防止通过字面量或原生 `Nat` 比较隐式偷渡公理。
- **编译器公理硬门禁**：在 `olean+kproof` 与 `--serve-kproof` 模式下，即使未在 `--allowed-axioms` 中显式排查，内核也会调用 `enforce_kproof_compiler_axiom_gate`：任何 `.kproof` 声明若传递触及 `Lean.trustCompiler`、`Lean.ofReduceBool` 或 `Lean.ofReduceNat`，一律返回 `DECLINED`（`unsupported compiler axiom: ...`，exit `2`）。
- **规范内置原语审计（`--verify-builtins`，生产推荐默认开启）**：由 `crates/flk-builtins-audit/src/lib.rs` 实现，固定审计 44 个核心内置声明（`CANONICAL_BUILTIN_NAMES`：`Nat`/`Nat.zero`/`Nat.succ`/`Nat.rec` 及 14 个 `Nat.*` 运算、`Bool`/`Bool.false`/`Bool.true`/`Bool.rec`、`String`/`String.ofByteArray`/`String.ofList`/`String.mk`、`ByteArray`/`ByteArray.IsValidUTF8`、`List`/`List.nil`/`List.cons`、`Char`/`Char.ofNat`、`UInt32`、`Eq`/`Eq.refl`、`Quot`/`Quot.mk`/`Quot.lift`/`Quot.ind`、`outParam`/`semiOutParam`/`optParam`/`autoParam`）与伴随原语的签名、种类与安全级，防止恶意基座或 `.kproof` 篡改内核内置语义。
- **`.flksnap` 快照安全边界（`crates/flk-frontend/src/snapshot.rs`）**：`.flksnap`（`FLKSNAP\x01`）采用 16 MiB 分条 SHA-256 + 域分离 TOC Merkle 根（`FLKSNAP_V1_ROOT`），**仅保证无密钥完整性（防磁盘损坏与截断），不提供加密签名或防篡改认证**——切勿在跨信任边界直接加载不可信来源的 `.flksnap`；如需核对与本地 `.olean` 源码的一致性，请叠加 `--verify-snapshot-inputs --lean-path ...`。通过 `--snapshot-in` 加载基座时，Receipt v1 始终附加 `snapshot_loaded_base` 污点（`verdict: "tainted_verified"`）。

### 3.5 单次 `--json`（含 Receipt v1）输出 Schema 与退出码契约

启用 `--json` 后，`stdout` 输出单行 RFC 8259 JSON（自 PR `#262` 起包含顶层 `schema_version: 1`、性能汇总 `runs[0]` 及确定性无计时噪声的 `receipt` 对象；`--stats` 统计与 `REJECTED:`/`DECLINED:` 诊断仅写 `stderr`）：

```json
{
  "kernel": "fast-lean-kernel",
  "schema_version": 1,
  "runs": [
    {
      "module": "Mathlib,ResearchSupport.Defs,Conjectures.Cuts.Task0001",
      "mode": "olean+kproof",
      "constants": 137706,
      "decls": 137706,
      "wall_s": 12.345678,
      "elapsed_ms": 12345.678,
      "peak_rss_mib": 381.800,
      "ok": true,
      "outcome": "accepted",
      "exit_code": 0,
      "policy": "olean_library",
      "threads": 8,
      "modules_loaded": 1373,
      "load_s": 3.210000,
      "dag_s": 0.450000,
      "check_s": 8.680000,
      "safe_checked": 137500,
      "inductive_blocks": 4120,
      "unsafe_skipped": 120,
      "trust_axioms": 0,
      "dag_nodes": 128000,
      "dag_edges": 310000,
      "ideal_weighted_speedup": 5.420,
      "cache_hits": 42010,
      "cache_misses": 18200,
      "modules": ["Mathlib", "ResearchSupport.Defs"],
      "kproof_files": ["path/to/Conjectures.Cuts.Task0001.kproof"],
      "kproof_modules": ["Conjectures.Cuts.Task0001"],
      "kproof_parse_ms": 8.780,
      "allowed_axioms": ["propext", "Classical.choice", "Quot.sound"],
      "disallowed_axioms": [],
      "used_axioms": ["Classical.choice", "propext"],
      "checked_axiom_roots": 1,
      "verdict": "tainted_verified",
      "tainted": true,
      "taint_reasons": ["olean_library_unsafe_skipped"],
      "axioms": ["Classical.choice", "propext"],
      "sorry_declarations": [],
      "failure_kind": null,
      "failure_reason": null
    }
  ],
  "receipt": {
    "schema_version": 1,
    "verifier": {
      "git_rev": "unknown",
      "version": "0.1.0",
      "policy": "olean_library",
      "flags": ["--allowed-axioms=Classical.choice,Quot.sound,propext", "--check-axioms-of=Conjectures.Cuts.Task0001", "mode=olean+kproof"]
    },
    "inputs": [
      {"kind": "kproof", "path": "path/to/Conjectures.Cuts.Task0001.kproof", "bytes": 795412, "sha256": "0000000000000000000000000000000000000000000000000000000000000000"}
    ],
    "targets": [
      {"name": "Conjectures.Cuts.Task0001", "type_sha256": "0000000000000000000000000000000000000000000000000000000000000000"}
    ],
    "verdict": "tainted_verified",
    "axioms": ["Classical.choice", "propext"],
    "sorry_declarations": [],
    "unsafe_skipped": 120,
    "trust_axioms": 0,
    "failure_kind": null,
    "failure_reason": null,
    "taint_reasons": ["olean_library_unsafe_skipped"]
  }
}
```

#### 核心字段说明（核对 `crates/flk-cli/src/lib.rs` `format_json_report_with_receipt` 与 `crates/flk-frontend/src/receipt.rs`）

| 字段 | 出现条件 | 含义 |
| :--- | :--- | :--- |
| `schema_version` / `receipt` | 总是（顶层） | Receipt v1 模式版本号（`1`）与确定性审计回执对象（不含耗时/RSS 噪声，含 `verifier`/`inputs`/`targets`/`verdict`/`axioms`/`sorry_declarations`/`taint_reasons`；可通过 `--receipt-out` 单独原子落盘并由 `--diff-receipt` 离线对比） |
| `mode` | 总是（`runs[0]`） | `"ndjson"` / `"olean"` / `"kproof"` / `"olean+kproof"` |
| `ok` / `outcome` / `exit_code` | 总是（`runs[0]`） | `true`+`"accepted"`+`0`、`false`+`"rejected"`+`1`、`false`+`"declined"`+`2` |
| `verdict` / `tainted` / `taint_reasons` / `axioms` / `sorry_declarations` / `failure_kind` / `failure_reason` | 总是（`runs[0]`） | Receipt v1 裁决与闭合污点摘要：`verdict` 取 `"verified"` / `"tainted_verified"` / `"rejected"` / `"declined"` / `"tool_error"`；`taint_reasons` 闭合集合包含 7 项：`olean_library_unsafe_skipped` / `public_only_skipped_private` / `lazy_proofs_partial` / `trust_compiler_axioms_present` / `sorry_axioms_present` / `permitted_extra_axioms` / `snapshot_loaded_base`；`failure_kind` 取 `null` 或 `"type_error"` / `"axiom_policy_violation"` / `"parse_error"` / `"unsupported_feature"` / `"io_error"` |
| `policy` | 总是（`runs[0]`） | 基座/顶层策略 `"strict_arena"` 或 `"olean_library"`（注：`olean+kproof` 增量仍固定按 `StrictArena` 复检） |
| `wall_s` / `elapsed_ms` / `peak_rss_mib` | 总是（`runs[0]`） | 端到端墙钟（秒/毫秒）；`peak_rss_mib` 在 Linux 读取 `/proc/self/status` `VmHWM`（非 Linux 平台返回 `0.000`） |
| `load_s` / `dag_s` / `check_s` | 总是（`runs[0]`） | `.olean` 加载（含 `kproof_parse_ms/1000`）、DAG 构建、并行类型检查分段耗时（秒） |
| `safe_checked` / `inductive_blocks` / `unsafe_skipped` / `trust_axioms` | 总是（`runs[0]`） | 安全核验通过数、归纳块数、`OleanLibrary` 下跳过的 `unsafe` 数、遇到编译器公理数 |
| `modules` | 有 `--olean` 时 | CLI 顶层入口模块列表（`modules_loaded` 为完整导入闭包 + `.kproof` 模块总数） |
| `lazy_proofs` / `wave_budget_mib` / `waves` / `theorems_stripped` / `peak_exprs` / `retained_exprs` / `reclaimed_exprs` | 启用 `--lazy-proofs` 时 | 流式惰性证明回收波次统计与表达式峰值/保留/回收计数 |
| `kproof_files` / `kproof_modules` / `kproof_parse_ms` | 有 `--kproof` 时 | 输入 `.kproof` 路径、解码头模块名、纯解码与 intern 累计毫秒数 |
| `allowed_axioms` / `disallowed_axioms` | 有 `--allowed-axioms` 时 | 请求的白名单数组与实际命中的越界公理（已排序） |
| `used_axioms` / `checked_axiom_roots` | 有 `--allowed-axioms` 或 `--check-axioms-of` 时 | 传递闭包实际使用的全部公理（已排序）与参与审计的声明根数量 |
| `error` | `ok == false` 时 | 结构化错误码与上下文详情（如 `DISALLOWED_AXIOM: ...`、`UNKNOWN_DECL: ...`、`CYCLIC_DECL: ...`） |

#### 单次 CLI 退出码契约（核对 `crates/flk-cli/src/lib.rs`）

| Exit Code | 状态语义 | 触发来源与说明 |
| :---: | :--- | :--- |
| **`0`** | **Accepted** | 全部声明核验与公理白名单/编译器公理门禁均通过 |
| **`1`** | **Rejected** | 类型/声明非法（`TYPE_MISMATCH`、`UNKNOWN_CONST`、`DUP_DECL`、`CYCLIC_DECL` 等）、`kproof_*` / `olean_*` 格式或合法性错误（不含 I/O 错误）、`StrictArena` 遇到 `unsafe`/`partial`、`UNKNOWN_DECL` 或 `DISALLOWED_AXIOM`（`stderr` 含 `REJECTED:`）；或在 `--diff-receipt --no-regressions` 下检出 TierA 信任回退 |
| **`2`** | **Declined / CLI 错误** | 1. 内核 **Declined**（`stderr` 含 `DECLINED:`）：遇到 `Lean.trustCompiler` / `Lean.ofReduceBool` / `Lean.ofReduceNat`、未实现特性 `UNIMPLEMENTED`，或文件系统/流 I/O 错误——**`kproof_io`、`olean_io` 及 NDJSON 文件/stdin 读取 I/O 错误**（`loader_error_outcome` / `check_ndjson_file_for_audit` / `read_ndjson_from_reader`，PR `#272`）；<br>2. **CLI 参数错误**（`stderr` 含 `error:`）：非法/缺失参数值、无效 `--kproof-root` 或违反参数互斥规则 |
| **`SIGABRT` (`134`)** | **致命崩溃 / OOM** | Release 开启 `panic = "abort"`，内存耗尽或内部 panic 通过 `SIGABRT` 终止，绝不伪装成 exit `1` |

---

## 四、`--serve-kproof` 常驻守护模式与 JSONL 线协议规范

`--serve-kproof` 由 `crates/flk-cli/src/lib.rs`（`KProofDaemonBackend`、`run_serve_kproof_mode`）与 `crates/flk-frontend/src/daemon.rs`（`serve_stdio` JSONL 传输层）协同实现，配合 `crates/flk-cli/src/sandbox_linux.rs` 提供可选 Linux Landlock + seccomp 自沙箱，并由 `tests/unit_kproof_daemon.rs` 与 `tests/redteam_daemon_m6.rs` 全量覆盖。

### 4.1 启动命令、路径沙箱与进程生命周期

```bash
GOLD_LEAN_PATH="$(cd /path/to/goldbach/lean && lake env printenv LEAN_PATH)"
LEAN_SYS_LIB="$(lean --print-prefix)/lib/lean"

# 启动常驻守护进程：预热并完整核验 Mathlib + ResearchSupport.Defs 基座一次
# 推荐生产环境始终配置 --kproof-root 与 --verify-builtins（Linux 下可叠加 --sandbox-dir）
# stdout 严格仅输出 JSONL 响应；--stats 诊断日志仅输出到 stderr
./target/release/fast-lean-kernel \
  --serve-kproof \
  --olean Mathlib \
  --olean ResearchSupport.Defs \
  --lean-path "${GOLD_LEAN_PATH}:${LEAN_SYS_LIB}" \
  --kproof-root /var/lib/goldbach/kproof_inbox \
  --verify-builtins \
  --allowed-axioms propext,Classical.choice,Quot.sound \
  -j 8 \
  --stats
```

也可以不带 `--olean` 启动纯自包含 `.kproof` 守护进程（此时默认策略为 `StrictArena`）：

```bash
./target/release/fast-lean-kernel \
  --serve-kproof \
  --kproof-root /var/lib/goldbach/kproof_inbox \
  --allowed-axioms propext,Classical.choice,Quot.sound \
  -j 4 --stats
```

- **路径沙箱（`--kproof-root <Dir>`，PR `#272` / `#268`）**：
  - 支持多次重复传参（可同时授权多个投递目录）；启动时执行 `std::fs::canonicalize` 并验证为存在目录（非法或非目录直接向 `stderr` 打印 `error: ...` 并 exit `2`）。
  - 启用 `--kproof-root` 后，每条 `check` 请求的 `kproof` 路径经 `resolve_daemon_kproof_path` 严格校验：拒收空路径、NUL 字节与任意 `..`（`Component::ParentDir`）组件；对绝对路径与相对路径（按顺序尝试各 `--kproof-root` 拼接，随后回退当前工作目录）执行 `canonicalize` 解析符号链接与 Windows Junction，强制最终规范路径**严格位于某授权根目录之内**（不能等于根目录自身、免疫 `/root_evil` 兄弟前缀碰撞，并兼容 Windows `\\?\` 磁盘/UNC 前缀）且必须是普通文件（`is_file()`）。
  - **错误脱敏防路径探测**：守护模式下，无论是否启用 `--kproof-root`，所有路径沙箱拦截与 `kproof_io` 错误一律脱敏返回固定文本 **`"kproof_io: failed to access kproof file"`**（`outcome: "error"`, `exit_code: 2`），绝不泄露宿主机真实路径或 OS 错误码（存在性/权限 oracle 防护）；当启用 `--kproof-root` 且触发单文件大小超限（256 MiB）时，同样脱敏返回 **`"kproof_limit: kproof file exceeds maximum size limit"`**（`outcome: "rejected"`, `exit_code: 1`）。
- **禁止混用参数**：`--serve-kproof` **严禁**与 `--kproof`、位置参数 `FILE.ndjson` 或 `--lazy-proofs` 同用（违反即报 CLI 错误并 exit `2`）。
- **启动预热与就绪探测约定**：
  - 守护进程启动后先校验 `--kproof-root`，再完成基座 `.olean`/`.olean.private`（或非 lazy `--snapshot-in`）加载、拓扑排序、`V2Session::from_arena`（或 `V2Session::from_verified_snapshot`）预验证与可选 `verify_builtins`（并构建 `BuiltinsPinWatchlist`），随后创建 `base_ckpt = arena.checkpoint()`、按需施加 `--sandbox-dir`（Linux Landlock + seccomp）并进入 `serve_stdio` 主循环。
  - **`stdout` 绝不打印 `READY` 文本 banner**，严格遵循 **1 非空请求行 → 1 JSON 响应行**（每条响应以 `\n` 结尾并立即 `flush()`）；纯空白行（仅含 ` `、`\t`、`\r` 且长度 `<= 1 MiB`）被静默忽略且不计入请求计数。
  - **推荐就绪握手**：客户端拉起子进程后直接向 `stdin` 写入 `{"cmd":"ping","id":"ready"}\n`，阻塞读取 `stdout` 首行；收到 `{"ok":true,"cmd":"ping","version":"kproof-daemon-v1","id":"ready"}` 即确认基座预热完成且协议版本匹配。
  - 若基座加载/拓扑/预验证失败，进程在读取 `stdin` 前直接向 `stderr` 打印 `REJECTED:`（exit `1`）或 `DECLINED:`（exit `2`，含 `olean_io`）并退出。
- **`--stats` 日志（仅写 `stderr`，绝不进入 `stdout`）**：
  - 启动就绪：`[fast-lean-kernel] daemon ready | base_modules=[...] base_decls=... policy=... threads=... preload=...s rss=...MiB`（若有 `--olean` 基座则紧跟 `  preload: modules=... bytes=... exprs=... elapsed=...s`）
  - 正常退出：`[fast-lean-kernel] daemon exit | requests=... accepted=... rejected=... declined=... errors=... uptime_ms=... cache_hits=... cache_misses=... rss=...MiB`
- **守护进程退出码**：
  - 收到 `shutdown` 命令或 `stdin` EOF：exit **`0`**
  - 启动期基座 `.olean` 加载或校验被拒：exit **`1`**（`REJECTED:`）或 **`2`**（`DECLINED:`，含 `olean_io`）
  - CLI 参数错误（含无效 `--kproof-root`）或运行期 `stdin`/`stdout` I/O 失败（含超过 8 MiB 无换行流丢弃上限 `I/O error in --serve-kproof: ...`）：exit **`2`**
  - 致命 OOM / panic：终止于 **`SIGABRT` (`134`)**

### 4.2 请求帧语法、1 MiB 帧上限与 8 MiB 无换行丢弃上限（核对 `crates/flk-frontend/src/daemon.rs`）

- **双层长度上限（PR `#272` 加固）**：
  - **`MAX_REQUEST_LINE_BYTES = 1024 * 1024`（1 MiB）**（不含行尾 `\n`，可选 `\r` 计入上限）：若单行超过 1 MiB 且在 8 MiB 内遇到 `\n`（或 EOF），该行会被一次性排空，计入 `requests` 与 `errors`，回复：
    `{"ok":false,"outcome":"error","exit_code":2,"decls":0,"elapsed_ms":0,"parse_ms":0,"used_axioms":[],"disallowed_axioms":[],"error":"request line exceeds 1 MiB"}`
    且守护进程**自动恢复**，继续处理后续合法行（非法 UTF-8、畸形 JSON 或非法字段类型同样自动恢复）。
  - **`MAX_OVERSIZED_LINE_DISCARD_BYTES = 8 * 1024 * 1024`（8 MiB）**：若恶意或损坏客户端持续发送超过 **8 MiB** 且无 `\n` 的连续字节流，`read_line` 立即中止读取并返回 `io::ErrorKind::InvalidData`（`"request line without newline exceeds maximum discard limit"`），守护进程向 `stderr` 打印 `I/O error in --serve-kproof: ...` 并以 exit **`2`** 退出，防止无限无换行流引发 CPU 空转 DoS。
- **严格字段白名单与控制命令约束**：每个请求必须是一个 JSON 对象，仅允许以下 **6 个键**，且**不允许重复键**、**不允许未知键**、**不允许尾随非空白字符**。控制命令（`ping`/`stats`/`shutdown`）**仅允许 `"cmd"` 与可选 `"id"`**，携带其余任何字段（哪怕值为 `null`）均返回 `outcome: "error"`, `exit_code: 2`（`"unexpected field for ping/stats/shutdown command"`，若帧合法则保留 `id`）；`check` 命令的可选字段（`allowed_axioms`/`roots`/`threads`）接受显式 JSON `null` 等价于省略（`id` 出现时仍必须为 JSON 字符串）：

| 请求字段 | 类型 | 适用命令 | 约束与说明 |
| :--- | :--- | :--- | :--- |
| `cmd` | `string`（可选） | 全部 | `"ping"` \| `"stats"` \| `"shutdown"` \| `"check"`；**省略时默认等同于 `"check"`**；其他取值返回 `error: "unknown command"` |
| `id` | `string`（可选） | 全部 | 请求关联 ID；仅当整条 JSON 帧语法与字段类型合法时才原样 JSON 转义回显在响应末尾 `"id":"..."`（含 `unknown command`、`unexpected field for ... command`、`check requires nonempty kproof` 等语义错）；省略时不输出 `"id"`；畸形 JSON / 非法字段类型 / 超 1 MiB 行不回显不可信 `id` |
| `kproof` | `string` | 仅 `check` | `.kproof` 本地普通文件路径（配置 `--kproof-root` 时可传相对路径或沙箱内绝对路径）；`"check"`（或省略 `cmd`）时必填且非空，否则返回 `error: "check requires nonempty kproof"` |
| `allowed_axioms` | `string[] \| null`（可选） | 仅 `check` | 单次请求公理白名单（`null` 等价省略，`[]` 表示禁止一切公理）。**受服务端 `--allowed-axioms` 安全上限约束（取交集，只缩不扩）** |
| `roots` | `string[] \| null`（可选） | 仅 `check` | 单次请求传递公理闭包审计的目标声明名列表（`null` 等价省略）；**严禁传空数组 `[]`**（触发 `REJECTED: INVALID_AXIOM_ROOTS`）。若服务端设置了 `--allowed-axioms` 或 `--check-axioms-of`，客户端 `roots` 仅作为扩展并集，绝不可替换或缩窄服务端强制根集 |
| `threads` | 正整数 `>= 1 \| null`（可选） | 仅 `check` | JSON 正整数（首位 `1..=9`，`null` 等价省略，`0`/负数/浮点数报错 `"threads must be a positive integer"`）；服务端按 `1..=eff_threads` 钳位（不可突破启动 `-j` 与宿主机核数上限） |

### 4.3 全部 4 种命令精确请求/响应样例

#### 1. `ping`（就绪探测与协议版本协商）

- **请求**：
  ```json
  {"cmd":"ping","id":"ready"}
  ```
- **响应**（协议版本冻结为 `"kproof-daemon-v1"`）：
  ```json
  {"ok":true,"cmd":"ping","version":"kproof-daemon-v1","id":"ready"}
  ```

#### 2. `stats`（累计计数与运行时长查询）

- **请求**：
  ```json
  {"cmd":"stats","id":"s1"}
  ```
- **响应**：
  ```json
  {"ok":true,"cmd":"stats","requests":5,"accepted":2,"rejected":1,"declined":0,"errors":0,"uptime_ms":142,"id":"s1"}
  ```
  > 注：`requests` 统计启动以来**每一条非空请求**（包括当前 `stats` 请求自身、`ping`、`shutdown` 与协议错误行），因此 `requests >= accepted + rejected + declined + errors`。

#### 3. `shutdown`（优雅停机）

- **请求**：
  ```json
  {"cmd":"shutdown","id":"bye"}
  ```
- **响应**：
  ```json
  {"ok":true,"cmd":"shutdown","id":"bye"}
  ```
  > 守护进程刷出该行后立即结束循环，**不再派发**缓冲区中紧随其后的任何行，可选向 `stderr` 打印 `--stats` 退出摘要后返回 exit `0`。

#### 4. `check`（增量 `.kproof` 核验与传递公理审计）

- **完整请求样例**（`cmd`、`id`、`allowed_axioms`、`roots`、`threads` 均可选，仅 `kproof` 必填）：
  ```json
  {"cmd":"check","id":"req-1","kproof":"/path/to/Conjectures.Cuts.Task0001.kproof","allowed_axioms":["propext","Classical.choice","Quot.sound"],"roots":["Conjectures.Cuts.Task0001"],"threads":4}
  ```
- **4 种 `outcome` 精确响应样例**（注意：`decls`、`elapsed_ms`、`parse_ms` 在守护响应中均为 **`u64` 整数**；`error` 在通过时固定为 `null`；`id` 仅当请求携带时出现在末尾；**守护响应 `CheckResponse` 不包含 Receipt v1 的 `verdict`/`tainted`/`taint_reasons` 字段**，如需完整污点回执与 `--receipt-out` 请使用单次 CLI 模式）：
  - **Accepted（`ok: true`, `exit_code: 0`）**：
    ```json
    {"ok":true,"outcome":"accepted","exit_code":0,"decls":487,"elapsed_ms":18,"parse_ms":9,"used_axioms":["Classical.choice","propext"],"disallowed_axioms":[],"error":null,"id":"req-1"}
    ```
  - **Rejected（`ok: false`, `exit_code: 1`）**——类型错误、循环依赖（`CYCLIC_DECL`）、畸形 `.kproof`、`DISALLOWED_AXIOM`、`UNKNOWN_DECL`、`INVALID_AXIOM_ROOTS`、`StrictArena` 拦截 `unsafe`/`partial`：
    ```json
    {"ok":false,"outcome":"rejected","exit_code":1,"decls":487,"elapsed_ms":16,"parse_ms":9,"used_axioms":["propext","sorryAx"],"disallowed_axioms":["sorryAx"],"error":"DISALLOWED_AXIOM: disallowed axiom(s): sorryAx","id":"req-1"}
    ```
  - **Declined（`ok: false`, `exit_code: 2`）**——增量证明直接或传递使用 `Lean.trustCompiler` / `Lean.ofReduceBool` / `Lean.ofReduceNat`：
    ```json
    {"ok":false,"outcome":"declined","exit_code":2,"decls":12,"elapsed_ms":5,"parse_ms":1,"used_axioms":["Lean.trustCompiler"],"disallowed_axioms":[],"error":"unsupported compiler axiom: Lean.trustCompiler","id":"req-1"}
    ```
  - **Error（`ok: false`, `exit_code: 2`）**——`kproof_io`（路径沙箱拦截、文件不存在、非普通文件、无权限，统一脱敏返回 `SANITIZED_KPROOF_IO_ERROR`）或协议/JSON 帧错误：
    ```json
    {"ok":false,"outcome":"error","exit_code":2,"decls":0,"elapsed_ms":0,"parse_ms":0,"used_axioms":[],"disallowed_axioms":[],"error":"kproof_io: failed to access kproof file","id":"req-1"}
    ```

### 4.4 传递公理审计策略边界与安全隔离不变量

以下不变量均已在 `crates/flk-cli/src/lib.rs`、`crates/flk-frontend/src/daemon.rs`、`crates/flk-frontend/src/parse/olean_loader.rs`、`crates/flk-kernel/src/lib.rs` 实现，并由 `tests/redteam_daemon_m6.rs` 回归锁死：

1. **跨请求无条件 `rollback_after_check()`**：
   - `serve_stdio` 在每次 `backend.check_kproof(&request)` 返回后、且在向 `stdout` 写入/刷新**之前**无条件调用 `backend.rollback_after_check()`（即使写入管道断开或核验失败，状态也已恢复干净）。
   - 回滚顺序：① `ReexportMergeDelta::restore_base(&mut arena)` 复原临时升级的基座 `Axiom` 槽；② `V2Session::rollback_delta()` 还原统一单值域会话状态至基座水位线；③ `arena.rollback(base_ckpt)` 无墓碑截断全部增量表并按上限收缩峰值容量；④ 截断并收缩 `visited_decl_gen` / `visited_expr_gen` 代数数组。
   - 若通过 Rust API 嵌入式调用，可直接使用 RAII 事务守卫 `V2Session::begin_tx(&mut arena) -> V2Transaction<'_>`：未显式调用 `commit()` / `try_commit()` 时，`Drop` 自动同时回滚 `V2Session` 与 `GlobalArena`。
2. **重导出循环依赖拦截（`CYCLIC_DECL`）**：
   - 当 `.kproof` 覆盖了基座已有 `Theorem`（不同证明体进入 `extra_theorems`）或将基座 `Axiom` 临时升级为 `Theorem`（进入 `upgraded_base_undo`）时，`topo_sort_arena_range_with_upgrades` 与 `check_reexport_and_upgrade_cycles`（以原子 `InductiveBlockSpan` 为节点执行统一 3 色 DFS）会拦截所有直接自证与跨基座/增量/构造子/递归器的传递依赖环，拒收为 `CYCLIC_DECL`（`outcome: "rejected"`, `exit_code: 1`）。
3. **增量强制 `StrictArena` + 增量 $O(\Delta)$ 编译器公理门禁 + `--verify-builtins` 监视表**：
   - 无论基座 `.olean` 采用何种策略，每个请求的 `.kproof` 增量、`extra_theorems` 与升级基座定理均以 `CheckPolicy::StrictArena` 校验（拒收 `unsafe`/`partial`）。
   - 若启动时启用 `--verify-builtins`，基座预热阶段运行 `verify_builtins(&arena)` 一次并构建 `BuiltinsPinWatchlist`；后续每个请求仅在 `.kproof` 增量触及受监控的内置/伴随声明时复审，未触及时零开销快跳过。
   - 编译器公理门禁在 `audit_daemon_axioms` 内通过 `collect_incremental_axioms` 与代数戳直接以 **$O(\Delta)$ 零全基座扫描**完成：优先检测 `kproof_roots` 是否传递触及 `Lean.trustCompiler` / `Lean.ofReduceBool` / `Lean.ofReduceNat`（命中即返回 `outcome: "declined"`, `exit_code: 2`），即使客户端传 `roots: ["True"]` 也绝不能漏检 `.kproof` 内偷渡的编译器公理；同时保证仅从非 `.kproof` 额外根可达的编译器公理不会抢占 `UNKNOWN_DECL` / `DISALLOWED_AXIOM`。
4. **传递公理审计策略边界（PR `#272` / `#268` 封堵）**：
   - **服务端 `--allowed-axioms` 强制并入 `kproof_root_names` 且不可放宽**：
     - 白名单上限：若启动时传入 `--allowed-axioms S`、请求传入 `allowed_axioms: C`，有效白名单为 **`S ∩ C`**（客户端只能收紧，绝不能放行 `S` 外的公理）；客户端省略或传 `null` 时沿用 `S`。仅当服务端未传 `--allowed-axioms` 时才完全采用客户端列表。
     - **审计根强制覆盖**：只要服务端配置了 `--allowed-axioms`，服务端**始终强制审计 `kproof_root_names ∪ default_check_axioms_of`**；客户端传入的非空 `roots` 仅与其取**并集**（`kproof_root_names ∪ default_check_axioms_of ∪ roots`），彻底封堵通过传入干净基座声明（如 `"roots": ["True"]`）绕过 `.kproof` 公理白名单检查的攻击面。
   - **服务端未设 `--allowed-axioms` 时的根集规则**：若启动时传入 `--check-axioms-of D`，有效根集为 `D ∪ roots`（不可丢弃 `D`）；若两者均未在 CLI 配置，传了非空 `roots` 则按 `roots` 审计，省略或 `null` 则默认审计 `kproof_root_names`。无论服务端如何配置，客户端传空数组 `"roots": []` 一律拒收 **`INVALID_AXIOM_ROOTS`**。
   - **隐式字面量与原生比较闭包**：与单次 CLI 共享 `collect_transitive_axioms_core` + `drain_expr_stack`，自动纳入 `LitNat`（`Nat`/`Nat.zero`/`Nat.succ`）、`LitStr`（`String`/`String.ofList`/`String.mk`/`List`/`List.nil`/`List.cons`/`Char`/`Char.ofNat`/`Nat`/`Nat.zero`/`Nat.succ`）与 `Nat.beq`/`Nat.ble`（`Bool`/`Bool.true`/`Bool.false`）的隐式依赖，通过代数戳 `audit_gen` 在 $O(\text{可达子图})$ 内完成，零全基座数组重分配。
   - **错误优先级说明**：若路径校验、解析或拓扑失败，返回 `used_axioms: []`、`disallowed_axioms: []`；若内核类型检查本身已失败（`Rejected`/`Declined`），仍会计算并返回 `used_axioms`/`disallowed_axioms` 便于排障，但保留原始内核错误而不将其覆盖为 `DISALLOWED_AXIOM`。
5. **路径沙箱与错误脱敏（`--kproof-root`，PR `#272` / `#268`）**：
   - 启用 `--kproof-root` 时，每个请求的 `kproof` 路径必须通过 `resolve_daemon_kproof_path` 规范化包含校验（拒收 `..`、NUL 字节、符号链接/Windows Junction 逃逸、根目录自身与 `/root_evil` 兄弟前缀碰撞）与普通文件校验（配合 `open_regular_kproof_file` 非阻塞打开，防止指向 FIFO 挂起守护进程）。
   - 任何路径沙箱拦截或 `kproof_io` 读取错误在守护响应中均脱敏为固定文本 `"kproof_io: failed to access kproof file"`（`outcome: "error"`, `exit_code: 2`）；在 `--kproof-root` 沙箱下触发 256 MiB 单文件大小上限时，脱敏为 `"kproof_limit: kproof file exceeds maximum size limit"`（`outcome: "rejected"`, `exit_code: 1`），不泄露宿主机真实路径。

---

## 五、Goldbach `CheckLemma.lean` 生产部署对接与脚本串联

### 5.1 与 `CheckLemma.lean` 串联的端到端职责流水线

推荐生产验证流水线按以下 4 步串联：

1. **前端导出与规范检查（`CheckLemma.lean`）**：在隔离环境中完成阶段 2（同名定理 `THEOREM`）与阶段 4（`STATEMENT` / `reduceShape` / `ppExpr`），并导出目标模块二进制 `.kproof`。
2. **离线头体检（`scripts/inspect_kproof.py`）**：校验 `KPRF\x01` 魔数、版本、表上限并落盘 SHA-256 指纹。
3. **异构内核复检 + 传递公理审计（Sieve，二进制名 `fast-lean-kernel`）**：
   - 高频评审池 / 在线服务：连接常驻 `fast-lean-kernel --serve-kproof`（推荐开启 `--kproof-root` 与 `--verify-builtins`，见 5.2 节）；
   - CI 离线批量任务：使用 `scripts/bench_goldbach_kproof.py` 或单次 `--json` 串联 `scripts/check_kproof_axioms_report.py`（见 5.3 节）。
4. **权威留档**：保存 `.kproof` SHA-256、核验结果 JSON（含 `outcome`、`used_axioms`、`disallowed_axioms`、`decls`、`elapsed_ms`）与工具链审计记录。

### 5.2 最小常驻客户端示例（Python `subprocess` 对接 `--serve-kproof`）

```python
import json, os, subprocess

gold_lean_path = os.environ["GOLD_LEAN_PATH"]
lean_sys_lib = os.environ["LEAN_SYS_LIB"]

cmd = [
    "./target/release/fast-lean-kernel",
    "--serve-kproof",
    "--olean", "Mathlib",
    "--olean", "ResearchSupport.Defs",
    "--lean-path", f"{gold_lean_path}:{lean_sys_lib}",
    "--kproof-root", "/var/lib/goldbach/kproof_inbox",
    "--allowed-axioms", "propext,Classical.choice,Quot.sound",
    "-j", "8",
    "--stats",
]
# stderr 继承父进程（或重定向至日志文件）；切勿设为 PIPE 而不消费，避免日志写满缓冲导致阻塞
proc = subprocess.Popen(
    cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    text=True, encoding="utf-8",
)

def rpc(req: dict) -> dict:
    proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"daemon exited early (rc={proc.wait()})")
    return json.loads(line)

# 1. 就绪探测（阻塞至基座加载并预验完成）
ready = rpc({"cmd": "ping", "id": "ready"})
assert ready["ok"] and ready["version"] == "kproof-daemon-v1"

# 2. 提交 .kproof 增量校验与传递公理审计
res = rpc({
    "cmd": "check",
    "id": "task-0001",
    "kproof": "Conjectures.Cuts.Task0001.kproof",  # 相对 --kproof-root 或沙箱内绝对路径
    "roots": ["Conjectures.Cuts.Task0001"],
})
assert res["ok"] and res["outcome"] == "accepted" and not res["disallowed_axioms"]

# 3. 查询统计并优雅停机
stats = rpc({"cmd": "stats", "id": "s1"})
bye = rpc({"cmd": "shutdown", "id": "bye"})
assert bye["ok"] and proc.wait() == 0
```

### 5.3 仓内生产工具脚本串联用法（核对 `scripts/*.py`）

#### 1. 批量单次核验与耗时/RSS 汇总：`scripts/bench_goldbach_kproof.py`

```bash
# 递归扫描目录中全部 *.kproof，逐个调用 fast-lean-kernel --json 核验并输出 Markdown / JSON 汇总
python3 scripts/bench_goldbach_kproof.py \
  --bin ./target/release/fast-lean-kernel \
  --olean Mathlib \
  --olean ResearchSupport.Defs \
  --lean-path "${GOLD_LEAN_PATH}:${LEAN_SYS_LIB}" \
  --allowed-axioms propext,Classical.choice,Quot.sound \
  --threads 8 \
  --timeout 120 \
  --strict \
  --json -o /tmp/goldbach_batch.json \
  path/to/kproof_dir
```

> 退出码：`--strict` 开启时仅当 `total > 0` 且 `accepted == total` 才返回 `0`，否则返回 `1`；路径缺失或参数非法返回 `2`。

#### 2. 传递公理审计聚合报表与硬门禁：`scripts/check_kproof_axioms_report.py`

> **输入格式注意**：`scripts/check_kproof_axioms_report.py` 解析的是 **`fast-lean-kernel --json` 的原始输出文件**（含 `runs[].{module, outcome, checked_axiom_roots, used_axioms, allowed_axioms, disallowed_axioms}`）或**单条 JSON 核验对象**（例如逐请求保存的 `--serve-kproof` `check` 响应 JSON）；不要直接喂入 `scripts/bench_goldbach_kproof.py` 的外层汇总 JSON（后者不含 `used_axioms` 字段）。

```bash
# 步骤 1：逐份生成 fast-lean-kernel 原始 --json 审计产物
mkdir -p /tmp/kproof_audit_runs
for kp in path/to/kproof_dir/*.kproof; do
  name="$(basename "$kp" .kproof)"
  ./target/release/fast-lean-kernel \
    --olean Mathlib \
    --olean ResearchSupport.Defs \
    --lean-path "${GOLD_LEAN_PATH}:${LEAN_SYS_LIB}" \
    --kproof "$kp" \
    --allowed-axioms propext,Classical.choice,Quot.sound \
    -j 8 --json > "/tmp/kproof_audit_runs/${name}.json" || true
done

# 步骤 2：聚合全部 JSON 产物生成 Markdown 公理审计报告并执行严格门禁（任一违规或非 accepted 即 exit 1）
python3 scripts/check_kproof_axioms_report.py \
  /tmp/kproof_audit_runs \
  --strict \
  -o /tmp/goldbach_axioms_report.md
```

#### 3. 常驻守护压测与 RSS 漂移门禁：`scripts/bench_kproof_daemon.py`

```bash
# 拉起 --serve-kproof，自动完成 ping 就绪探测、多轮循环 check、stats、shutdown，
# 统计 ready_ms、p50/p90/p99/max_ms、吞吐量与 Linux /proc/<pid>/status VmRSS 漂移
python3 scripts/bench_kproof_daemon.py \
  --bin ./target/release/fast-lean-kernel \
  --olean Mathlib \
  --olean ResearchSupport.Defs \
  --lean-path "${GOLD_LEAN_PATH}:${LEAN_SYS_LIB}" \
  --allowed-axioms propext,Classical.choice,Quot.sound \
  --kproof path/to/kproof_dir \
  --repeat 5 \
  --threads 8 \
  --timeout 60 \
  --max-p50-ms 250 \
  --max-rss-drift-mib 64 \
  --strict \
  --json -o /tmp/daemon_bench.json
```

#### 4. 惰性证明回收 RSS 门禁渲染：`scripts/render_lazy_rss_report.py`

```bash
# 校验并渲染 bench_data/baselines/m5_cp08_olean_lazy_rss.json（或自定义实测基线）
python3 scripts/render_lazy_rss_report.py \
  --input bench_data/baselines/m5_cp08_olean_lazy_rss.json \
  --min-rss-drop-pct 45 \
  --max-peak-rss-gib 2.5 \
  --require-accepted
```

---

## 六、实测性能与内存预算表

> **数据诚实与口径说明**：下列全部数据严格区分**已实测基线（注明 commit、宿主机、线程数与内外计时口径；峰值 RSS 一律取单进程峰值，严禁跨进程求和）**与**待实机测量项**。

### 6.1 已实测：Goldbach `.kproof` 解码与历史 v1 增量守护原语微基准

数据来源：`bench_data/baselines/m4_wave3_48c_microbench.json`（`tests/bench_kernel_micro.rs`，48 核 Linux，历史 v1 基线；v2 已将增量会话层演进为 `V2Session` / `V2Transaction`，最新 v2 实测见 `docs/BENCHMARK_HISTORY.md`）与 `docs/CHECKPOINT_LOG.md`：

| 基准项 | 样本规模 / 工况 | 实测延迟 | 实测吞吐 / 加速比 |
| :--- | :--- | :--- | :--- |
| **真实 Goldbach `.kproof` 解析** | `Task8e78ac21647ba04105f97cb2.kproof`（`795,412 B ≈ 795 KB`，`6,481` names / `5` levels / `101,339` exprs / `487` constants，45 轮） | **`p50 = 8.78 ms`**（mean `8.90 ms`, min `8.42 ms`） | **`11.39M exprs/s`** / **`85.24 MB/s`**（`112.4 ops/s`） |
| **合成 `.kproof` 解析** | `141,226 B`（`20,000` exprs / `200` constants / `1` inductive block，61 轮） | **`p50 = 1.67 ms`**（mean `1.72 ms`, min `1.63 ms`） | **`11.66M exprs/s`** / **`78.49 MB/s`**（`582.8 ops/s`） |
| **大型 Goldbach `.kproof` 解析** | `Task670f9d4e3ff2b80ff35d23ed.kproof`（`4.71 MB`，`17,004` names / `619,394` exprs / `2,684` constants / `10` inductive blocks） | **`109.7 ms`**（含 10 个归纳块重组） | `~5.65M exprs/s` |
| **`DeclDag::from_arena_range`** | `20,000` 总声明（`79,941` exprs）之上增量 `200` 声明（`base_decl_id = 19,800`） | **`p50 = 0.056 ms`**（对比全量 `7.945 ms`） | **`140.83×` vs 全量建图**（`17,498 ops/s`） |
| **`MonotonicSessionCache::retain_below`** | 8 线程，`6,144` 条目保留 `3,072`、驱逐 `3,072` | **`p50 = 0.115 ms`**（15 轮总 `1.729 ms`） | **`26.64M evictions/s`**（保留后命中率 `0.50`） |
| **`MonotonicSessionCache` 并发扩展** | `cold_empty_scaling`（2.4M ops） / `mixed_scaling`（1.6M ops，命中率 `~77.3%`） | 16T 空桶 `5.07 ms` / 16T 混合 `19.79 ms` | 16T 空桶 **`473.17M ops/s` (`8.38×`)**；混合 **`80.86M ops/s` (`4.84×`)** |

### 6.2 已实测：全量 `Init` / `Std` / `Lean` 端到端全证明核验与 `--lazy-proofs` RSS（`#158` + `#172` + `#236` + `#281`）

数据来源：`bench_data/baselines/m5_cp08_olean_lazy_rss.json`（`M5-WaveA-118-Verified`，commit `90810e7`，PR `#281` 48 核 Xeon 5118 Linux 实测刷新；Lean 4.36.0 `.olean` + `.olean.server` + `.olean.private`；`4` 线程；`--wave-budget-mib 24`；**模式为 `end_to_end_streaming_full_proofs_verified`，全部定理证明 100% 真实核验 `ACCEPTED`**）：

| 目标闭包 | 模块数 / 声明数 | 急加载全量核验（墙钟 / 峰值 RSS） | `--lazy-proofs` 流式核验（墙钟 / 峰值 RSS / 波次） | 实测 RSS 降幅 | 已验并剥离定理 / 表达式回收率 | 全证明状态 |
| :--- | ---: | ---: | ---: | :---: | ---: | :---: |
| **`Init`** | `668` / `66,150` | `17.869s` / `373.4 MiB` | `22.206s` / **`197.4 MiB`**（16 波） | **`-47.1%`** | `45,588` / `81.5%` | **ACCEPTED** |
| **`Std`** | `994` / `111,901` | `26.644s` / `533.4 MiB` | `35.570s` / **`282.1 MiB`**（27 波） | **`-47.1%`** | `76,428` / `77.1%` | **ACCEPTED** |
| **`Lean`** | `2,419` / `212,552` | `34.748s` / `1,056.4 MiB` | `50.705s` / **`418.4 MiB`**（70 波） | **`-60.4%`** | `89,752` / `64.3%` | **ACCEPTED** |

> **历史 `#158` 里程碑对照**：Wave-2a 首次修复 `Init.Data.Char.Basic` OOM 时（`bench_data/baselines/m4_wave2a_48c_init_matrix.json`，48 核 Linux 8T），`Init.Data.Char.Basic` 为 `0.146s / 31.5 MiB`、`Init.Classical` 为 `0.268s / 55.0 MiB`、全量 `Init` 为 `20.42s / 1,329.8 MiB`；经后续 `#131`/`#205`/`#206`/`#231`/`#256` 演进后，现已进一步压降至上表水平，且 `Std` 与 `Lean` 全量闭包均已全证明通关。
>
> **多根 Lake 加载实测**（`docs/CHECKPOINT_LOG.md` `#160`）：真实 10 根 Lake 搜索路径加载+拓扑排序 `Mathlib.Init`（1,372 模块 / `940.8 MB` / `137,219` 声明 / `53,766` `.olean.private` 升级）耗时 `11.79s`；`Batteries.Logic`（1,120 模块 / `747.4 MB`）耗时 `2.08s`。

### 6.3 已实测：同口径 `.olean` 核验对比官方 `leanchecker --fresh`

#### （A）严格同机单线程外部计时与峰值工作集对照（`ed31908`）

数据来源：`bench_data/baselines/issue238_ed31908_win_1t_flk.json` vs `bench_data/baselines/issue238_ed31908_win_1t_leck.json`（同机 Windows 11 i5-12400，Lean 4.36.0，双方均锁定单核亲和性与 `1` 线程，排除第 0 轮预热后交替测量 4 轮取外部进程墙钟中位数，内存取 `PeakWorkingSetSize` 单进程峰值）：

| 模块 | 声明数 | `fast-lean-kernel` 1T 外部墙钟 / 单进程峰值 | `leanchecker --fresh` 1T 外部墙钟 / 单进程峰值 | 1T 外部墙钟加速 | 峰值内存比值 |
| :--- | ---: | ---: | ---: | :---: | :---: |
| `Init.Prelude` | `2,352` | `0.121s` / `15.13 MiB` | `0.732s` / `51.31 MiB` | **`6.06×`** | `0.29×` |
| `Init.Core` | `4,487` | `0.249s` / `19.18 MiB` | `0.988s` / `58.00 MiB` | **`3.97×`** | `0.33×` |
| `Init.Data.Nat.Basic` | `5,349` | `0.390s` / `19.98 MiB` | `1.109s` / `60.33 MiB` | **`2.85×`** | `0.33×` |
| `Init.Data.List.Basic` | `6,102` | `0.534s` / `21.67 MiB` | `1.272s` / `62.80 MiB` | **`2.38×`** | `0.35×` |
| **4 模块汇总（墙钟求和 / 单进程最大峰值）** | **`18,290`** | **`1.293s`** / max **`21.67 MiB`** | **`4.102s`** / max **`62.80 MiB`** | **`3.17×`** | **`0.35×`** |

#### （B）Linux 48 核 8 线程多线程吞吐参考（`m4_wave2a_48c_olean_vs_leck.json`）

> **口径提示（按 PR `#243` / `#238` 反形式主义要求显式声明）**：该组 Linux 基线中 `fast-lean-kernel` 运行于 `--threads 8`（进程内墙钟合计 `0.456s`，单进程最大峰值 RSS **`30.89 MiB`**，出现于 `Init.Data.List.Basic`），而对照侧 `leanchecker --fresh` 运行于默认线程配置（外部进程墙钟合计 `4.658s`，单进程最大峰值 RSS **`113.76 MiB`**，出现于 `Init.Data.List.Basic`）。两组数据存在线程数与内外计时口径差异，仅作多线程吞吐参考，不作单核等价加速解读。

### 6.4 内存预算不变量与常驻部署容量建议

- **已验证内核内存不变量**：
  - `ExprHot` 严格 **16 字节**（编译期断言 `size_of::<ExprHot>() == 16`），开放寻址哈希表按 4 字节/槽紧凑存储；
  - 统一单值域 `kernel_v2` 具备声明级显式 scratch 复用与回收；
  - `GlobalArena::rollback`、`V2Session::rollback_delta` 与 `KProofDaemonBackend::rollback_after_check` 均在每次请求后回滚增量表并按容量上限收缩 `Vec`，防止偶发超大 `.kproof` 请求造成常驻进程长期 RSS 膨胀。
- **常驻 `--serve-kproof` 当前基座加载方式与压测建议**：
  - 当前 `--serve-kproof` 启动预热支持急加载 `.olean` 或加载非 lazy `.flksnap` 快照（与 `--lazy-proofs` 互斥），基座内存与基座 `.olean` 闭包规模成正比（作为参考：`Lean` 2,419 模块急加载完整核验峰值 RSS 为 `1,056.4 MiB`）。
  - 针对真实全量 `Mathlib + ResearchSupport.Defs` 生产环境，**切勿依赖估算值直接上线**——请在目标部署主机上执行第 5.3 节中的 `scripts/bench_kproof_daemon.py`（配合 `--max-p50-ms` 与 `--max-rss-drift-mib` 门禁）冻结本机热态基线与内存配额。

---

## 七、常见错误码与故障排查清单

### 7.1 错误码速查与标准化处置手册

| 错误码 / 错误文本 | 阶段 / 退出码（单次 \| 守护） | 根因说明（对应源码实现） | 标准化处置措施 |
| :--- | :---: | :--- | :--- |
| **`kproof_magic`** | 解析 / `1` \| `1` (`rejected`) | 前 5 字节不是 `b"KPRF\x01"` 或文件不足 5 字节（`crates/flk-frontend/src/parse/kproof.rs`） | 用 `scripts/inspect_kproof.py --strict` 检查文件头，确认产物来自 `CheckLemma` `--export-kproof` 且未经文本/CRLF 破坏 |
| **`kproof_truncated`** | 解析 / `1` \| `1` (`rejected`) | EOF 截断或偏移加法溢出 | 重新导出 `.kproof` 并比对 `inspect_kproof.py` 输出的 `sha256` |
| **`kproof_overflow`** | 解析 / `1` \| `1` (`rejected`) | LEB128 超过 10 字节 `u64`、`BVar`/`Proj::idx`/`Regular(height)` 超 `u32::MAX`、`Name::Num` 超 `u64::MAX`、或 `LitNat` 超 `65_536` B | 排查畸形二进制、超大 `LitNat` 常量或超 `u64::MAX` 的数值名称段 |
| **`kproof_limit`** | 解析 / `1` \| `1` (`rejected`) | 文件大于 `DEFAULT_MAX_KPROOF_FILE_BYTES`（256 MiB）、超出 `MAX_NAMES`/`MAX_LEVELS`/`MAX_EXPRS`/`MAX_CONSTANTS`/`MAX_LIST_LEN`/`MAX_STR_BYTES` 或 `GlobalArena` 索引耗尽（启用 `--kproof-root` 时单文件大小超限脱敏返回 `kproof_limit: kproof file exceeds maximum size limit`） | 拆分超大单文件证明为子引理 `.kproof`；确认磁盘文件在读取期间未被并发追加写入 |
| **`kproof_format`** | 解析 / `1` \| `1` (`rejected`) | 非法 tag/bool/BinderInfo/UTF-8、DAG 越界/前向引用、**含 `FVar`/`MVar`/`MData`（`tag >= 10`）或 `quotInfo`（`ctag = 7`）**、单包重名常量、孤儿构造子/递归器、或尾随字节 | 升级至最新 `CheckLemma.lean` `KProof.encodeModule`；确认已剥离顶层 `MData`、无自由/元变量且未声明 `Quot.*` 原语 |
| **`kproof_io`** | 加载 / **`2` (`declined`)** \| **`2` (`error`)** | `.kproof` 路径不存在、指向目录/FIFO/socket（非普通文件，经 `open_regular_kproof_file` 非阻塞拦截）、无权限，或违反 `--kproof-root` 沙箱（含 `..`、NUL 字节或符号链接/Junction 逃逸）；守护模式统一脱敏返回 **`kproof_io: failed to access kproof file`** | 核对路径位于已授权的 `--kproof-root` 内且为可读普通文件，避免 `..` 或指向沙箱外的符号链接/Junction；单次 CLI 返回 `DECLINED` (exit `2`)，守护模式返回 `outcome: "error"`, `exit_code: 2` |
| **`olean_io` / NDJSON I/O** | 加载 / **`2` (`declined`)** \| 启动 **`2`** | `.olean`/sidecar 或 NDJSON 文件/`stdin` 打开、元数据或读取发生系统 I/O 错误（`loader_error_outcome` / `check_ndjson_file_for_audit` / `read_ndjson_from_reader`） | 排查磁盘权限、挂载状态、文件句柄或管道断开；均返回 `DECLINED`（exit `2`）而非 `REJECTED`（exit `1`） |
| **`SNAPSHOT_INPUT_MISSING` / `SNAPSHOT_INPUT_DRIFT` / `SNAPSHOT_LAZY_UNSUPPORTED_IN_DAEMON`** | 快照 / `1` \| 启动 `1` | `--verify-snapshot-inputs` 发现 `.flksnap` 记录的原始 `.olean` 缺失或 SHA-256 漂移；或尝试将 `--lazy-proofs` 生成的快照传入 `--serve-kproof` | 重新生成 `.flksnap` 快照并核对 `--lean-path`；守护模式必须使用完整非 lazy `.flksnap` 快照 |
| **`DISALLOWED_AXIOM`** | 审计 / `1` \| `1` (`rejected`) | 目标声明传递公理闭包（含 `LitNat`/`LitStr`/`Nat.beq`/`Nat.ble` 隐式依赖，及守护启用 `--allowed-axioms` 时强制并入的全部 `kproof_root_names`）命中白名单外公理（如 `sorryAx`），或守护客户端企图放宽服务端 `--allowed-axioms` 安全上限 | 查看响应 `used_axioms` 与 `disallowed_axioms` 定位违规公理；确认未混入 `sorry` 且符合服务端白名单上限 |
| **`UNKNOWN_DECL`** | 审计 / `1` \| `1` (`rejected`) | `--check-axioms-of` 或守护请求 `roots` 中存在 arena 内找不到的声明名 | 核对目标声明全名拼写（含命名空间前缀），确认目标 `.kproof` 已实际包含该声明 |
| **`INVALID_AXIOM_ROOTS`** | 守护审计 / — \| `1` (`rejected`) | 守护请求显式传入空数组 `"roots": []`（`crates/flk-cli/src/lib.rs` 禁止绕过审计） | 若需使用默认根（整包 `.kproof` 声明），请**省略 `roots` 字段**而非传入 `[]` |
| **`CYCLIC_DECL`** | 拓扑/环检 / `1` \| `1` (`rejected`) | 增量声明、重导出定理（`extra_theorems`）或基座 `Axiom -> Theorem` 升级构成直接自证或跨单元传递循环依赖 | 排查是否存在循环重导出、反向依赖或用目标定理自身证明基座公理的构造 |
| **`unsupported compiler axiom: ...`** | 核验/门禁 / `2` \| `2` (`declined`) | `.kproof` 直接或传递使用 `Lean.trustCompiler` / `Lean.ofReduceBool` / `Lean.ofReduceNat`（如 `native_decide`） | 替换 `native_decide` 为纯内核可验证证明（如 `decide` / 显式归约），纯内核验证不接受编译器信任公理 |
| **`UNKNOWN_CONST`** | 核验 / `1` \| `1` (`rejected`) | 引用常量未在前序基座或 `.kproof` 中注册，或 `safe` 声明引用了被隐藏的 `unsafe` 声明 | 补齐缺失的 `--olean` / 前置 `.kproof` 或 `--lean-path` 目录；移除对 `unsafe` 声明的依赖 |
| **`DUP_DECL` / `olean_duplicate_constant`** | 合并/DAG / `1` \| `1` (`rejected`) | 不兼容重复声明（与基座签名冲突、非定理重定义、或同一增量内不同证明体重复） | 核对是否与基座声明冲突或重复加载不兼容定义；确认导出基座与守护预热基座版本一致 |
| **`olean_missing_module`** | 加载 / `1` \| 启动 `1` | `OleanSearchPath::resolve` 在搜索根中找不到 `<Mod>.olean` | 若传了 `--lean-path`，确认已同时包含 `$(lean --print-prefix)/lib/lean` 及全部 `.lake/packages/*/build/lib/lean`，且模块已 `lake build` |
| **`olean_toolchain_mismatch` / `olean_module_changed`** | 加载 / `1` \| 启动 `1` | 导入闭包混用不同 Lean 版本/`git_hash`，或并发编译导致 `.olean` 在发现与读取间被原地修改（TOCTOU 守卫） | 运行 `python3 scripts/audit_local_oleans.py --root <dir> --strict` 定位混编目录；避免在验证期间并发覆盖 `.olean` 产物 |
| **`olean_path_escape` / `olean_import_cycle` / `olean_private_conflict`** | 加载 / `1` \| 启动 `1` | 软链逃逸搜索根、模块循环导入、或 `.olean.private` 签名与公共 `.olean` 冲突 | 检查软链边界，清理陈旧 `.olean.private`/`.olean.server` 残留并全量重编 |
| **守护协议错误**（`request line exceeds 1 MiB` / `invalid UTF-8` / `unknown request field` / `duplicate request field` / `unexpected field for ping/stats/shutdown command` / `unknown command` / `check requires nonempty kproof` / `threads must be a positive integer`；以及超过 8 MiB 无换行流触发的 `request line without newline exceeds maximum discard limit`） | 守护协议 / — \| `2` (`error`) / 进程 `2` | 客户端发送了超 1 MiB 行、非法 UTF-8、非法 JSON、未知/重复键、控制命令携带多余字段、非正整数 `threads`、缺失 `kproof`，或连续无换行流超过 `MAX_OVERSIZED_LINE_DISCARD_BYTES`（8 MiB） | 1 MiB–8 MiB 超限行与语法/字段错误会自动恢复；超过 8 MiB 无换行流会直接断开退出 exit `2`，须修复客户端换行分帧与序列化逻辑 |

### 7.2 排障决策树

```mermaid
flowchart TD
    S["执行 fast-lean-kernel (单次 CLI 或 --serve-kproof)"] --> M{"是单次 CLI 还是常驻守护?"}

    M -->|"单次 CLI"| R{"退出码是多少?"}
    R -->|"exit 0"| OK["Accepted: 类型核验与传递公理闭包全绿"]
    R -->|"SIGABRT / 134"| ABORT["进程 Abort / OOM (panic = abort): 检查容器内存上限, 改用 --lazy-proofs --wave-budget-mib 24 或降低 -j 线程数"]
    R -->|"exit 2"| E2{"stderr 前缀是 error: 还是 DECLINED: ?"}
    R -->|"exit 1"| E1["读取 JSON error 字段或 stderr REJECTED: 行"]

    E2 -->|"error:"| CLI["CLI 参数错误: 检查是否混用 --serve-kproof 与 --kproof/--lazy-proofs、--kproof-root 是否有效, 或混用 .ndjson 位置参数"]
    E2 -->|"DECLINED:"| DEC["编译器公理门禁或文件系统 I/O 拒收: 检查 kproof_io/olean_io 路径权限, 或移除 native_decide / Lean.trustCompiler 等依赖"]

    M -->|"--serve-kproof"| D{"是否能收到 ping 响应?"}
    D -->|"启动即退出 (exit 1/2)"| D0["查看 stderr: 排查 CLI 参数/--kproof-root 校验失败、基座 --olean 加载失败, 或运行期超 8 MiB 无换行流中止"]
    D -->|"ping 正常"| D1{"check 响应 outcome 是什么?"}
    D1 -->|"accepted (exit_code 0)"| DOK["通过: 核对 used_axioms 与 disallowed_axioms"]
    D1 -->|"declined (exit_code 2)"| DEC
    D1 -->|"error (exit_code 2)"| DERR["检查 error 字段: kproof_io 排查 --kproof-root 沙箱/路径/非普通文件; 协议错误排查 1 MiB 行长、UTF-8、控制命令多余字段与正整数 threads"]
    D1 -->|"rejected (exit_code 1)"| E1

    E1 --> K{"错误码分类"}
    K -->|"kproof_magic / truncated / overflow / limit / format"| KP["先跑 scripts/inspect_kproof.py --strict; 核对 KPRF\\x01、<=256 MiB、无 FVar/MVar/MData/quotInfo 并重新 --export-kproof"]
    K -->|"olean_missing_module / toolchain_mismatch / module_changed / private_conflict"| OT["检查 --lean-path 是否包含 sysroot lib/lean 与全部 Lake 包, 并运行 scripts/audit_local_oleans.py --strict"]
    K -->|"UNKNOWN_CONST / DUP_DECL / olean_duplicate_constant / CYCLIC_DECL"| UK["补齐前置基座模块; 检查重导出循环依赖、不兼容签名冲突或 safe 引用 unsafe"]
    K -->|"DISALLOWED_AXIOM / UNKNOWN_DECL / INVALID_AXIOM_ROOTS"| AX["检查 used_axioms/disallowed_axioms、目标声明全名拼写、服务端 --allowed-axioms 上限, 并禁止传空 roots: []"]
```
