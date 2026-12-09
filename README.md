# `fast-lean-kernel`

> **Rust 极速并行 Lean 4 独立校验内核**（值域 `is_def_eq_val` 显式栈 Lazy NbE + 调用局部追踪式 NbE GC + 零 `mmap` 抗歧义双前端 NDJSON / `.olean` + `KProof (KPRF\x01)` 增量流式/守护校验与 Linux Landlock/seccomp 自沙箱 + 单调会话缓存）
>
> 双轨目标：
> 1. **轨道 A（Arena）**：在 [`arena.lean-lang.org`](https://arena.lean-lang.org/) 保持 `0` 误放行（`98/98 bad`）+ `0` 误拒收（`140/140 good`）+ 完整 266 语料契约，持续推进大型库（`Init`/`Std`/`Cedar`/`Mathlib`）端到端核验与性能优化；
> 2. **轨道 B（Goldbach / AI4S 生产引擎）**：通过 `.olean`/`.olean.private`/`.olean.server` + `--lazy-proofs` 两阶段流式回收 + `--serve-kproof` 常驻守护（含 `--kproof-root` / `--sandbox-dir` 沙箱）+ `--verify-builtins` + `--allowed-axioms` 传递公理审计与 Receipt v1，替代并数倍提速官方 C++ `leanchecker`。

## 当前主干实况快照（`origin/main @ 174fbb2`）

- **代码规模与最小 TCB**：`src/` 共 **96,992 LOC**（44 个 `.rs` 文件，`src/lib.rs` 全库 **`#![forbid(unsafe_code)]`**，通过 `wasm32-unknown-unknown --no-default-features` 零 I/O CI 门禁；全仓唯一受控 `unsafe` 位于二进制专属 Linux 沙箱 `src/sandbox_linux.rs`）；`tests/` 共 **49,067 LOC**（26 个集成测试文件）；Rust `#[test]` 共 **706 条**（`311` 源码内联 + `395` 集成测试，含 `29` 条环境门控 `#[ignore]`）；直接依赖仅 **5 个 crate**（纯核 **4 个**，零 `memmap2` / `libc` / `serde` / `build.rs` / `proc-macro`）。
- **脚本与基线治理**：`scripts/` 共 **59 个脚本**（`55` `.py` + `4` `.sh`），`run_scripts_selftest.py --strict`、`check_repo_docs.py` 与 `check_guard_mutation.py --strict`（**57/57 KILLED**）全绿；`bench_data/` 共 **49** 个通过 `scripts/validate_baselines_schema.py --root bench_data --strict` 校验的受控基线与清单。
- **最新实测里程碑**（完整三方 A/B、全 10 家对照与负向结果见 [`docs/HANDOFF_ROADMAP.md`](./docs/HANDOFF_ROADMAP.md) 与 [`docs/BENCHMARK_HISTORY.md`](./docs/BENCHMARK_HISTORY.md)）：
  - **32C 同机三方 A/B（`32c-sa5-8xlarge64-linux-x86_64`，AMD EPYC 9754，PR `#252`/`#171`）**：`238/238 PASS`（`98/98 bad` `0` 误放行 + `140/140 good`）；4T 并发墙钟 **`3.311s`**（较 CP08 `10.084s` 提速 **`3.05×`**，较 PR `#289` `8.107s` 提速 **`2.45×`**）；4T 串行 **`9.367s`**（`p50 = 2.36 ms`, `p90 = 10.54 ms`, `p99 = 859.8 ms`），硬件指令数 `108.35B`（较 CP08 **`2.32×`** 削减），峰值 RSS 较 CP08 暴降 **`18.1×`**（`7,992.0 → 441.4 MiB`）；本地 4T 墙钟总耗时领先全部 10/10 Arena 对手，同物理量虚拟时间（`instructions:u / 6e9`）下 Heavy 18 题领先 `official`/`con-ron`/`nanoda`/`alien`/`pestka`/`mathgraph` 6 家，同时如实记录 `shared-subterm` 较 PR `#289` 回退（`0.012s → 0.271s`）与 `short-circuit-and-bad` 墙钟波动（`0.554s → 0.675s`）。
  - **Arena 提交就绪度**：[`docs/arena/fast-lean-kernel.yaml`](./docs/arena/fast-lean-kernel.yaml) `rev` 已锁定至 `174fbb27bcd5474d2c85ffa77a313b3bb9ea4575`，`scripts/check_release_readiness.py` 严格 **10/10 GO**，32C 预算 `bench_data/budgets/m5_32c_default.json` 收紧至 `11.709s`。
  - **真证明校验 `--lazy-proofs`（`174fbb2`，32C 4T，Lean 4.36.0）**：`Init` Eager `7.296s / 389.1 MiB` → Lazy `9.901s / 197.5 MiB`（**`-49.2%` RSS**；`--verify-builtins` 仅 `7.303s`）、`Std` `11.618s / 504.7 MiB` → `17.122s / 258.8 MiB`（**`-48.7%`**）、`Lean` `15.204s / 972.6 MiB` → `22.824s / 430.8 MiB`（**`-55.7%`**），`safe_checked_lazy >= safe_checked_eager` 零漏检，全量 `ACCEPTED`。
  - **诚实覆盖边界**：本地 238 语料匹配官方 Arena 45/55 公共用例；10 个外部大型正例中 6 个已在独立 Windows 试测（`init`/`std`/`magma-string-n4`/`con-leche` 通过，`magma-string-pair-n9` 120s 超时，`cedar` 触达 9.2 GiB 本地护栏），其余 4 个大库（`cslib`/`mathlib`/`navier-stokes-euler`/`reachability`）待实测。

## 快速导航

### 核心文档（单一事实源）
- **续跑 / 唤醒总账本（SSOT）**：[`docs/HANDOFF_ROADMAP.md`](./docs/HANDOFF_ROADMAP.md)
- **架构全景、14 维遥测与巨石文件拆分路线**：[`docs/ARCHITECTURE_AND_METHODS.md`](./docs/ARCHITECTURE_AND_METHODS.md)
- **Arena 提交 10 项门禁、实测 PGO 记录与 Checker YAML**：[`docs/arena/SUBMISSION_CHECKLIST.md`](./docs/arena/SUBMISSION_CHECKLIST.md) | [`docs/arena/fast-lean-kernel.yaml`](./docs/arena/fast-lean-kernel.yaml)
- **Goldbach `KProof` 与 `--serve-kproof` 接入指南**：[`docs/GOLDBACH_INTEGRATION_GUIDE.md`](./docs/GOLDBACH_INTEGRATION_GUIDE.md)
- **基准演进账本与数据飞轮**：[`docs/BENCHMARK_HISTORY.md`](./docs/BENCHMARK_HISTORY.md) | [`docs/DATA_FLYWHEEL.md`](./docs/DATA_FLYWHEEL.md) | [`bench_data/README.md`](./bench_data/README.md)

### 多 Agent 治理与角色书
- **战队总章程与文件独占表**：[`docs/agents/TEAM_CHARTER.md`](./docs/agents/TEAM_CHARTER.md)
- **总控职责与反形式主义红线**：[`docs/agents/ROLE_0_LEAD.md`](./docs/agents/ROLE_0_LEAD.md)
- **弱模型防翻车 SOP**：[`docs/agents/WEAK_MODEL_SOP.md`](./docs/agents/WEAK_MODEL_SOP.md)
- **各角色书**：[0 号 总控](./docs/agents/ROLE_0_LEAD.md) | [1 号 底座与双前端](./docs/agents/ROLE_1_FRONTEND_ARENA.md) | [2 号 Lazy NbE & DefEq](./docs/agents/ROLE_2_NBE_DEFEQ.md) | [3 号 归纳类型攻坚](./docs/agents/ROLE_3_INDUCTIVE_SPEC.md) | [4 号 红队与考古](./docs/agents/ROLE_4_REDTEAM_AUDITOR.md) | [5 号 并发与赛马](./docs/agents/ROLE_5_PERF_RACER.md) | [J 号 弱模型池](./docs/agents/ROLE_JUNIOR_POOL.md)
- **历史归档（已结项）**：[`docs/agents/TASK_M0_M1_PLAN.md`](./docs/agents/TASK_M0_M1_PLAN.md)（M0+M1 初期批次任务书，仅作历史追溯）

## 常用构建、校验与门禁命令

```bash
# 1. 锁定依赖发布构建、格式检查、Clippy 零告警与全量测试
cargo fmt --check
cargo build --release --locked
cargo clippy --all-targets --locked -- -D warnings
cargo test --release --locked

# 2. 仓库卫生、文档链接、Arena YAML、基线 Schema、脚本自检与发布就绪度门禁
python3 scripts/audit_repo_hygiene.py --strict
python3 scripts/check_repo_docs.py
python3 scripts/verify_arena_yaml.py docs/arena/fast-lean-kernel.yaml
python3 scripts/validate_baselines_schema.py --root bench_data --strict
python3 scripts/run_scripts_selftest.py --strict
python3 scripts/check_release_readiness.py --arena bench_data/baselines/m5_head_32c_arena238.json --profile bench_data/baselines/m5_head_32c_profile238_4t.json --yaml docs/arena/fast-lean-kernel.yaml --lazy-rss bench_data/baselines/m5_head_32c_olean_lazy_rss.json

# 3. 本地 Arena 238/266 健全性与延迟基准
python3 scripts/run_arena_bench.py --bin ./target/release/fast-lean-kernel --tests ~/arena-assets --threads 4 --jobs 8 --timeout 120

# 4. Lean .olean + 两阶段 --lazy-proofs 流式全量校验
./target/release/fast-lean-kernel --olean Init --lean-path "$LEAN_INIT_LIB" --lazy-proofs --threads 4 --json

# 5. 随时喊停一键留档与备份
bash scripts/checkpoint_backup.sh "checkpoint reason"
```
