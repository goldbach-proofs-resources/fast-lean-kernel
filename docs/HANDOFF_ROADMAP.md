# Sieve 主干现状与交接账本 (`HANDOFF_ROADMAP.md`)

> **用途**：本文件是 `Sieve`（原 `fast-lean-kernel`，`https://github.com/goldbach-proofs-resources/sieve`）的**单一状态事实源（SSOT）与跨会话交接入口**。  
> **任务分配**：全部待办任务、文件锁与验收标准统一维护于 **[`docs/INDUSTRIALIZATION_DISPATCH.md`](./INDUSTRIALIZATION_DISPATCH.md)**。  
> **快照时间**：`2026-12-17`（对照 `origin/main @ 34c9629`，已合入 PR `#333`、Phase 0 全部修复 PR `#348`–`#356` 与 `IND-301` `#357`；本 PR 落盘 `IND-101`–`IND-103` 基线）。  
> **当前阶段**：**Phase 0（`IND-001`–`IND-008`）、`IND-301` 与 Phase 1 基线/A/B（`IND-101`–`IND-103`）已完成**；Phase 1 仅余 `IND-104`（`--verify-builtins` 覆盖核查）。

---

## 一、主干实况盘点（`origin/main @ 34c9629`，Rust 代码同 `3edc106` / `80751db`）

| 维度 | 实测数值 | 状态与说明 |
| :--- | :--- | :--- |
| **Rust 总代码量** | **131,735 LOC**（68 个 `.rs` 文件） | `crates/` **73,892** + `src/` **23** + `tests/` **57,820**（新增 `redteam_compute_levels.rs` 与 `unit_budget_speculate.rs`） |
| **核心内核（`flk-kernel`）** | **29,006 LOC**（15 个 `.rs` 文件） | 较 `738c305`（`29,344 LOC`）净减 **338 LOC**（`IND-001` 删减 `compute.rs` 净 1,303 行）；`#![forbid(unsafe_code)]`；`flk-ir` 9,073 LOC；`flk-builtins-audit` 5,678 LOC |
| **Rust `#[test]` 计数** | **580 条**（`crates/` 168 + `tests/` 412，含 24 `#[ignore]`） | `goldbach-ci-xupt` `release-fast` 全量 **556 passed / 0 failed / 24 ignored**；`force-iter` 差分门禁 **139 passed / 0 failed** |
| **Guard-Mutation 守卫** | **65 条**（`tests/guard_mutation/guards.toml`） | `IND-002` 新增 2 条 `OPEN_LEVELS` 守卫；全量 **65/65 KILLED** |
| **直接/锁定依赖** | `Cargo.lock` **19 个包**（含 8 个 workspace crate） | 核心 `--no-default-features` 仅 `memchr`、`rustc-hash`、`num-bigint`、`num-traits`（无 `serde`/`memmap2`/`libc`） |
| **`scripts/` 工具池** | **60 个文件**（55 `.py` + 5 `.sh`） | 冻结新建脚本（仅允许修复既有脚本或删重） |
| **GitHub Actions CI** | **PASS**（`34c9629` / run `50001859665`） | `#348` 合入后既有 Landlock 抖动已消除；`#348` 后连续 **11/11** 全绿 |
| **Release Readiness** | **NO-GO** | `docs/arena/sieve.yaml` `rev` 仍刻意保持 `e8b76ea`（待 Phase 2 收口与 `IND-104` 后再升级） |
| **GitHub 开放看板** | **8 Open Issues / 1 Open PR**（本 PR 合并后） | 见第四节；`IND-301`（`#337`）已关闭 6 条过期/已替代 PR、5 个 Milestone（`M0`–`M4`）并更新仓库 About 与 8 条 Label 描述 |
| **开源归属（`NOTICE`）** | **已补齐（PR `#333` 已合入）** | 根级 [`NOTICE`](../NOTICE) 与 `README.md` / `docs/arena/sieve.yaml` 已写明派生自 `Goldbach-Proofs/leck`（Apache-2.0） |
| **上游 Arena（`sieve`）** | **锁定 v1 `41d90a1`**（`2026-12-10`） | `bad 98/0/0`，`good 145 ✅ / 1 ❌ / 4 🚫`，`🤷 28 ✅ / 2 ⌛`（5 个大库未过） |

---

## 二、Phase 0 状态（P0 止血与合规）

详细验收标准与后续 Phase 1–3 任务见 [`docs/INDUSTRIALIZATION_DISPATCH.md`](./INDUSTRIALIZATION_DISPATCH.md)：

1. **`IND-005`（Track B · `#346`）✅ 已合入（PR `#348`）**：修复 `crates/flk-cli/src/sandbox_linux.rs` 单线程竞态（300 ms fail-closed 退避）、`seccomp(TSYNC)` 严格 `ret == 0`、`openat` 逐段无跟随打开防尾斜杠/中间软链绕过，以及 `olean_fast::discover` 单元素免起线程；Linux 7.0 `taskset -c 0,1` 压测 **0/100 失败**（基线 **7/30**）。
2. **`IND-001`（Track A · `#342`）✅ 已合入（PR `#349`）**：移除 `crates/flk-kernel/src/compute.rs` 的 `dite`/`ite`/`List.*` 捷径及死代码（净减 1,303 行），为 `make_thunk` 擦除补 `!SYMBOLIC &&` 守卫，补齐 2 条 0 公理 `StrictArena` 红队 PoC（修复前均 `Accepted`）。
3. **`IND-002`（Track A · `#343`）✅ 已合入（PR `#350`）**：`compute.rs` `self.s.closed` 两处补齐 `OPEN_LEVELS` 守卫，新增 `tests/redteam_compute_levels.rs`（6 条用例，修复前 5/5 负例 `Accepted`）与 2 条变异守卫。
4. **`IND-003`（Track A · `#344`）✅ 已合入（PR `#351`）**：`V2Session::verify_wave_durable` 失败/`Declined` 原子回滚，`restore_checkpoint` 以 `self.failed |= ckpt.failed` 保证毒化严格单调，`TxQueryCache` 失效清空 `compute`，`V2Transaction` 增加 O(1) `arena_mut()` 校验与 `extra_theorems`/`inductive_blocks` 检查。
5. **`IND-004`（Track A · `#345`）✅ 已合入（PR `#352`）**：`infer`/`check_inner` `Val::Let` 与 `reduce::core` 补齐 `with_native_frame`（修复前 1 MiB 栈触发 `SIGABRT`），`reduce_app` `ABS` lambda 补 `charge_step()`。
6. **`IND-006`（Track A · `#347`）✅ 已合入（PR `#353` + `#354`）**：`#353` 为 `level.rs` 补齐迭代深度与 `imax` 分支预算上限；`#354` 解耦 `in_speculate: bool` 与 `budget: u64`、补齐 `delta` 计步与 `has_compute_budget()`（`>= 2_000_000_000`）。*注：将剩余预算直接透传至 `compute.rs` `Machine::fuel` 留作后续可选改进，未在 `#354` 顺手改动。*
7. **`IND-007`（Track D · `#335`）✅ 已合入（PR `#356`）**：`scripts/check_tier_b_pr.py` 补齐 `crates/flk-{builtins-audit,ffi,wasm}/`、`NOTICE`、`LICENSE`、`scripts/audit_repo_hygiene.py` 禁区与前导点文件（如 `.gitignore`）匹配及 `--self-test`。
8. **`IND-008`（Track D）✅ 已完成**：GitHub 仓库已由 `fast-lean-kernel` Rename 为 `goldbach-proofs-resources/sieve`（确认 301 重定向与 200 访问；Cargo 包/二进制改名留作独立原子单 `IND-302` / `#341`）。

---

## 三、性能与基准现状（严格诚实披露）

- **Phase 1 结构化基线（已落盘，`48c-goldbach-ci-xupt-linux-x86_64`，`2026-12-17`，`IND-101`–`IND-103`）**：
  - 48 核无限流（`cpu.max = max 100000`）、`/tmp` `96 GiB` `tmpfs`、`perf_event_paranoid = 2`（测完已恢复 `4`）、`100.00%` `instructions:u` 覆盖，4 组待测二进制均以 generic x86-64 `--release --locked`（无 `-Ctarget-cpu=native`、无 PGO）编译。
  - **Arena-266 / 238**：`80751db`（Rust/Cargo 同 `3edc106`/`34c9629`）Arena-266 **266/266 PASS**（1T `12.46s` / 4T `12.61s`，`0 unsound`）；Arena-238 并发 `12.45s`，串行 4T `109.23B`（`21.96s` / `3,284 MiB`）。候选 PR `#318`（未合入）将并发降到 **`4.08s`**（`3.05×`）、`n36` RSS 降到 `156 MiB`，但串行总指令升至 `121.81B`。
  - **10/10 大型 NDJSON + 2 例 `eta-struct`**：**全部 10/10 `rc=0` ACCEPTED**（v1 上游 5 个失败项 `navier-stokes-euler`/`cedar`/`mathlib`/`con-leche`/`cslib` 全部通过；8/10 与 `sources.json` SHA-256 逐字节一致）；2 例 `eta-struct` 均 `<0.01s` 结束（与 `leck_v055` 退出码一致）。
  - **关键同机对比（`-j 4` 3× 中位数）**：`mathlib` `80751db` `38.38s / 399.51B / 3,279M` vs `leck_v055` `38.18s / 398.06B / 1,659M`（基本打平，RSS 高 `1.98×`），PR `#318` **`36.83s / 388.70B / 3,248M`**（wall `-3.5%`、instr `-2.4%`）；Phase 0 全部 8 PR 在 `mathlib` 上仅增加 `+0.10%` wall / `+0.22%` instr。
  - **已暴露短板（详见 [`docs/BENCHMARK_HISTORY.md`](./BENCHMARK_HISTORY.md)）**：`magma-string-pair-n9` 差 `199.6×`（缺单自由变量 `captured` thunk 缓存，~35 LOC）、`magma-string-n4` 差 `27.5×`（含 `IND-001` `3.33×`）；`-j 1` 大库峰值 RSS 高 `1.46×–2.25×`（主因 `OwnedProgram::from_arena()` 期间双份表示并存，对应 `#326`）。
- **上游 `arena.lean-lang.org`（`sieve @ 41d90a1`，v1，2026-12-17 实时读取）**：
  - 未通过 5 个大库：`navier-stokes-euler`（`✋` 误拒收）、`cedar`（`💥`）、`mathlib`（`💥`）、`con-leche`（`⌛`）、`cslib`（`⌛`），以及 2 例 `🤷` 超时（`eta-struct-major-no-whnf`、`eta-struct-major-and-no-whnf`）。
  - 对比 2026-12-17 榜首区间（`mathlib` NDJSON 虚拟时间）：`lean-jl` `48.8s`、`leck-kernel` `51.2s`（墙钟 `24.0s` / `1.6 GB`）、`alien` `52.3s`、`nano-lean` `53.6s`、`rpylean` `65.9s`、`slean` `70.6s`、`gruszka` `74.9s`（`1.8 GB`）。
- **v2 `.olean` 与 `Arena-238` 实测（`48c-goldbach-ci-xupt`，`--release`，单次冒烟，不可与 Arena NDJSON 虚拟时间直比）**：
  - 历史参考（`c0d8b88`）：`Init` `-j 16` `0.86s / 1,391 MiB`；`Batteries` `1.37s / 1,523 MiB`；`Mathlib` eager `11.94s / 5,135 MiB`（`user 141.0s`）、`--lazy-proofs` `41.93s / 3,143 MiB`；`Goldbach Main` eager `21.12s / 7,021 MiB`、`--lazy-proofs` `61.43s / 3,514 MiB`。
  - **最新（`3edc106`，Phase 0 合入后，`exit=0`）**：
    - `Init` `-j 16 --allow-unsafe`：`0.86s / 1,415 MiB`（`user 9.40s`）；
    - `Batteries` `-j 16 --allow-unsafe`：`1.36s / 1,519 MiB`（`user 14.18s`）；
    - `Mathlib` `-j 16 --allow-unsafe` eager：`11.87s / 5,134 MiB`（`user 143.98s`）；`--lazy-proofs`：`41.74s / 3,096 MiB`（`user 231.30s`）；
    - `Goldbach Main` `-j 16 --allow-unsafe` eager：`20.73s / 7,043 MiB`（`user 228.13s`）；
    - `Arena-238`（`--release`, 4T, `jobs=8`）：**238/238 PASS**（`98/98 bad`, `140/140 good`），`12.38s`（同机 `release-fast` 基线 `863df71` 为 `12.14s`、合体为 `12.53s`，1T/4T 严格一致性矩阵 0 分歧）。
- 完整数字见 [`docs/BENCHMARK_HISTORY.md`](./BENCHMARK_HISTORY.md)。

---

## 四、开放 GitHub 看板（截至 `2026-12-17`，`IND-301` / `#337` 清理后）

- **Open Issues（8 条）**：`#310`（外部 `Batteries`/`Mathlib` 复现，待跟进 Windows `peak_rss_mib()`）、`#326`（NDJSON 直写与多核解析，未落地）、`#334`（3 份规格文档旧称谓）、`#336`（`.gitignore` Python 缓存）、`#338`（`IND-207` Goldbach 接入指南对齐 v2）、`#339`（`ndjson.rs`/`receipt.rs` 边角修复）、`#340`（`IND-203` `flk-ffi`/`flk-wasm` 收口）、`#341`（`IND-302` Cargo 包/二进制改名 `sieve`）。*注：`#123`、`#294`、`#323`–`#325`、`#327`–`#329`、`#335`、`#337` 与 Phase 0 `#342`–`#347` 均已关闭。*
- **Open PRs（1 条）**：仅保留 **`#318`**（`capture.rs`/`compute.rs`/`lib.rs` 性能优化 PR，已完成逐行健全性审计 `SAFE TO MERGE` 与 `ci-xupt` 全量同机 A/B，待确认 `update-branch` 并合入）。*注：`#244`/`#255`/`#260`/`#263`/`#314`（实查 `#314` 12 个文件亦全部位于已退役 v1 `src/`）与 `#319`（已在 `583bdca` 完整移植）均已附说明关闭。*
- **Milestones / 元信息**：`M0`–`M4`（5 个，均 `open=0`）已关闭；仓库 About 描述与 5 个 topics、8 条 Label 描述已与 `TEAM_CHARTER.md` 对齐。

---

## 五、下次会话唤醒步骤

1. 阅读本文件与 [`docs/INDUSTRIALIZATION_DISPATCH.md`](./INDUSTRIALIZATION_DISPATCH.md)，确认当前所处阶段与活跃任务卡。
2. 检查 `git fetch origin && git status`，确认无人在同一核心文件上并发开单。
3. **当前推荐首单**：
   - **Phase 1 收尾与高 ROI 优化**：评审合入 PR **`#318`**；补齐 **`IND-104`**（`--verify-builtins` 覆盖核查）；按 `IND-103` 决议推进 `compute.rs` `captured` 单变量 thunk 缓存（抹平 `magma-string-pair-n9`）与 **`#326`**（NDJSON 直写 `OwnedProgram` 消除 2× 峰值 RSS）；
   - `Track B` 推进 **`IND-203`**（`#340`）与 **`IND-207`**（`#338`）；
   - `Track D` 可按需清理低优杂项 **`#334`**、**`#336`**。
4. 每次改动在独立 `git worktree` 进行，遵循“一卡一 PR、负向测试、同口径 JSON、文档同步”原则。

---

## 附录：历史里程碑摘要（v1 → v2）

- **M0–M5（2026-12-07 → 2026-12-09，v1 止于 `174fbb2`）**：建成双世界 `ExprPool` ↔ `NbeArena` 引擎、显式栈 Lazy NbE、`.olean`/`.olean.private` 两阶段 `--lazy-proofs`、`KPRF\x01` 守护、`ReceiptV1`、Guard-Mutation CI 与 32C 同机 Arena-238 基线（`174fbb2` 4T 并发 `3.311s`，4T 串行 `9.367s` / `441.4 MiB` / `108.35B` instr，`238/238 PASS`）。详表见 [`docs/BENCHMARK_HISTORY.md`](./BENCHMARK_HISTORY.md)。
- **v1 上游冻结（2026-12-10，`41d90a1`）**：以 `checkers/sieve.yaml` 接入 `leanprover/lean-kernel-arena`（PR `#443`/`#448`）。
- **v2 切换（2026-12-16，`d49dff7` → PR `#315` `e8b76ea` → `738c305`）**：引入派生自 `Goldbach-Proofs/leck` 的单值域统一 `Val` 内核并退役 v1 与 `src/sched`；拆分 7-Crate 工作区；加入流式 `.flksnap`、`V2Transaction`、抽离 `flk-builtins-audit`、加固 Linux 沙箱、新增 `flk-ffi`/`flk-wasm` 与 `rustfmt` 门禁。
- **Phase 0 工业化止血（2026-12-17，PR `#333` `863df71` → `#356` `7845711`）**：补齐 `NOTICE` 与 `INDUSTRIALIZATION_DISPATCH.md`，仓库改名为 `sieve`；合入 8 个原子 PR 清零 `IND-001`–`IND-007`（关闭 `#342`–`#347`、`#335`），Guard-Mutation 增至 `65/65 KILLED`，消除 `main` CI 的 Landlock 抖动，完成 `Init`/`Batteries`/`Mathlib`/`Goldbach Main` `--release` `.olean` 冒烟；并完成 `IND-301`（`#337`）看板与元信息清理。
