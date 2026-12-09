# `fast-lean-kernel`

> **Rust 极速并行 Lean 4 独立校验内核**（显式栈 Lazy NbE + 调用局部追踪式 NbE GC + 零拷贝双前端 NDJSON / `.olean` + `KProof (KPRF\x01)` 增量流式/守护校验 + 单调会话缓存）
>
> 双轨目标：
> 1. **轨道 A（Arena）**：在 [`arena.lean-lang.org`](https://arena.lean-lang.org/) 保持 `0` 误放行（`98/98 bad`）+ `0` 误拒收（`140/140 good`）+ 完整 266 语料契约，持续推进大型库（`Init`/`Std`/`Cedar`/`Mathlib`）端到端核验与性能优化；
> 2. **轨道 B（Goldbach / AI4S 生产引擎）**：通过 `.olean`/`.olean.private`/`.olean.server` + `--lazy-proofs` 两阶段流式回收 + `--serve-kproof` 常驻守护（含 `--kproof-root` 路径沙箱）+ `--allowed-axioms` 传递公理审计，替代并数倍提速官方 C++ `leanchecker`。

## 当前主干实况快照（`origin/main @ b4d801d`）

- **代码规模**：`src/` 共 **71,231 LOC**（31 个 `.rs` 文件，`51,571` 生产 + `19,660` 内联单测；类型检查核 `0 unsafe`，全仓唯一 `unsafe` 为文件加载边界单处只读 `Mmap::map`）；`tests/` 共 **43,952 LOC**（26 个集成测试文件）；Rust `#[test]` 共 **640 条**（`255` 库单测 + `9` CLI 单测 + `376` 集成测试，含 `29` 条环境门控 `#[ignore]`；`cargo test --release --locked --lib` 在 `33a5b6d` 实测 `251/251 PASS`）；直接依赖固定为 **6 个纯 Rust/mmap crate**（无 `serde`）。
- **脚本与基线治理**：`scripts/` 经 `#242` 精简后为 **56 个脚本**（`52` 个 `.py` + `4` 个 `.sh`，净删 `21` 个无引用冗余/碎片脚本）；`bench_data/` 共 **40** 个通过 `scripts/validate_baselines_schema.py --root bench_data --strict` 校验的受控基线与清单。
- **最新实测里程碑**（详表与负向结果见 [`docs/HANDOFF_ROADMAP.md`](./docs/HANDOFF_ROADMAP.md) 与 [`docs/BENCHMARK_HISTORY.md`](./docs/BENCHMARK_HISTORY.md)）：
  - **Arena 266 全量对拍与 48C 同机 A/B（`48c-xeon-5118-linux-x86_64`，PR `#281`）**：`266/266 PASS`（`98/98 bad` `0` 误放行 + `140/140 good` + `28/28` 上游静态预期完全一致）；4T 并发墙钟 `21.44s`（`--threads 4 --jobs 8`），4T 串行 `53.91s`（`p50 = 3.64 ms`, `p90 = 15.16 ms`），峰值 RSS 较 CP08 暴降 **`16.5×`**（`7,992.4 → 483.8 MiB`），同时如实记录 NbE GC 触发频率导致的 `magma-list-pair-n21` 延迟退化（`3.56s → 15.68s`）待调优。
  - **Arena 提交就绪度（PR `#281`）**：[`docs/arena/fast-lean-kernel.yaml`](./docs/arena/fast-lean-kernel.yaml) `rev` 已锁定至代码等价提交 `33a5b6d717488dd4a20bebd224b11878c0d2539e`，`scripts/check_release_readiness.py` 严格 **10/10 GO**，LLVM 23.1.1 三阶段 PGO 流水线已打通。
  - **真证明校验 `--lazy-proofs`（`90810e7`，48C 4T，Lean 4.36.0）**：`Init` `-47.1%`（`197.4 MiB`）、`Std` `-47.1%`（`282.1 MiB`）、`Lean` `-60.4%`（`418.4 MiB`），`safe_checked_lazy >= safe_checked_eager`（零漏检），全量 `ACCEPTED`。
  - **同线程 `.olean` 对拍 `leanchecker --fresh`（`ed31908`，Windows 1T 外部墙钟）**：4 模块（18,290 声明）总墙钟 `1.293s` vs `4.102s`（**`3.17×`**），最大单模块峰值 RSS **`21.7` vs `62.8 MiB`（`0.35×`）**。
  - **诚实覆盖边界**：本地 238 语料匹配官方 Arena 45/55 公共用例；10 个外部大型正例中 6 个已在独立 Windows 试测（`init`/`std`/`magma-string-n4`/`con-leche` 通过，`magma-string-pair-n9` 120s 超时，`cedar` 触达 9.2 GiB 本地护栏），其余 4 个大库（`cslib`/`mathlib`/`navier-stokes-euler`/`reachability`）待实测。

## 快速导航

### 核心文档（单一事实源）
- **续跑 / 唤醒总账本（SSOT）**：[`docs/HANDOFF_ROADMAP.md`](./docs/HANDOFF_ROADMAP.md)
- **架构全景、14 维遥测与巨石文件拆分路线**：[`docs/ARCHITECTURE_AND_METHODS.md`](./docs/ARCHITECTURE_AND_METHODS.md)
- **Arena 提交 10 项门禁、实测 PGO 记录与 Checker YAML**：[`docs/arena/SUBMISSION_CHECKLIST.md`](./docs/arena/SUBMISSION_CHECKLIST.md) | [`docs/arena/fast-lean-kernel.yaml`](./docs/arena/fast-lean-kernel.yaml)
- **Goldbach `KProof` 与 `--serve-kproof` 接入指南**（由 `#216` / PR `#276` 同步维护）：[`docs/GOLDBACH_INTEGRATION_GUIDE.md`](./docs/GOLDBACH_INTEGRATION_GUIDE.md)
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
python3 scripts/check_release_readiness.py --arena bench_data/baselines/m5_head_48c_arena238.json --profile bench_data/baselines/m5_head_48c_profile238_4t.json --yaml docs/arena/fast-lean-kernel.yaml --lazy-rss bench_data/baselines/m5_cp08_olean_lazy_rss.json

# 3. 本地 Arena 238/266 健全性与延迟基准
python3 scripts/run_arena_bench.py --bin ./target/release/fast-lean-kernel --tests ~/arena-assets --threads 4 --jobs 8 --timeout 120

# 4. Lean .olean + 两阶段 --lazy-proofs 流式全量校验
./target/release/fast-lean-kernel --olean Init --lean-path "$LEAN_INIT_LIB" --lazy-proofs --threads 4 --json

# 5. 随时喊停一键留档与备份
bash scripts/checkpoint_backup.sh "checkpoint reason"
```
