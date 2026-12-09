# 续跑留档与下次唤醒 Roadmap (`HANDOFF_ROADMAP.md`)

> **用途**：本文件是 `fast-lean-kernel` 项目的**唯一进度事实源（SSOT）与跨会话唤醒记忆**。  
> **对齐基线**：`origin/main @ b4d801d`（2026-12-09，已完成 Wave-A 全量健全性合入、`#240` CI 收紧、`#118` `.olean` 零拷贝、`#238`/`#173` 48C 同机 A/B + LLVM 23.1.1 PGO + Arena 10/10 就绪，以及 `#242` 文档清理与 `scripts/` 精简；`docs/GOLDBACH_INTEGRATION_GUIDE.md` 同步由 `#216` / PR `#276` 负责）。  
> **反形式主义红线**：全体角色（0/1/2/3/4/5/J 号）必须严格遵守 [`docs/agents/ROLE_0_LEAD.md`](./agents/ROLE_0_LEAD.md) 第 3 节与 [`docs/agents/TEAM_CHARTER.md`](./agents/TEAM_CHARTER.md) 铁律 4——**禁止空钩子假验证、禁止跨机混比与隐藏更强对手、禁止累加串行 RSS、禁止刷碎片脚本与零实测合入、负面结果（超时/OOM/回退）必须如实落盘**。

---

## 一、主干实况与里程碑总览（`origin/main @ b4d801d`）

### 1. 代码库与门禁盘点（实测口径）
| 维度 | 当前实测数值（`origin/main @ b4d801d` + `#242`） | 说明 |
| :--- | :--- | :--- |
| **Rust 源码（`src/`）** | **71,231 LOC**（31 个 `.rs` 文件：`51,571` 生产 / `19,660` 内联单测） | 类型检查核 `0 unsafe`；全仓唯一 `unsafe` 为文件加载边界单处只读 `Mmap::map` |
| **Rust 集成与红队测试（`tests/`）** | **43,952 LOC**（26 个 `.rs` 文件） | 含 `redteam_soundness_m4` (45)、`redteam_daemon_m6` (34)、`unit_kproof_*` (83)、`unit_parallel_kernel` (27)、`unit_olean_lazy` (19) 等 |
| **Rust `#[test]` 总数** | **640 条**（`255` 库 + `9` CLI + `376` 集成） | 含 `29` 条环境门控 `#[ignore]`，`611` 条常跑；`cargo test --release --locked --lib` 在 `33a5b6d` 实测 `251/251 PASS` |
| **直接 Cargo 依赖** | **6 个 crate** | `memmap2`、`memchr`、`rustc-hash`、`num-bigint`、`num-traits`、`crossbeam-deque`（无 `serde`） |
| **`scripts/` 工具池** | **56 个脚本**（`52` `.py` + `4` `.sh`） | 经 `#242` 净删 `21` 个无引用冗余渲染器/碎片脚本（原 `77` 个 / `73 .py + 4 .sh`） |
| **`bench_data/` 受控基线** | **40 个 JSON/JSONL 文件** | `scripts/validate_baselines_schema.py --root bench_data --strict` `40/40 PASS (0 warnings)` |
| **Arena 发布就绪度** | **`10 / 10 GO`**（`rev = 33a5b6d7...`） | `docs/arena/fast-lean-kernel.yaml` 已锁定代码等价 SHA，`scripts/check_release_readiness.py` 严格全绿 |

### 2. 已合入 `origin/main` 的核心里程碑
- **`M0`–`M4` 与 `M5/M6` 基础底座 ✅**：零拷贝 NDJSON / `.olean`/`.olean.private`/`.olean.server` + `KProof (KPRF\x01)` 前端、显式栈 Lazy NbE + 调用局部追踪式 `nbe_gc.rs`（`#206`）、6 阶段归纳/嵌套归纳/递归器/商类型校验、加权 `DeclDag` + `MonotonicSessionCache`、`--lazy-proofs` 两阶段流式 CLI（`#172`/`#231`）、`--serve-kproof` 常驻守护（`#207`/`#215`）、`u64`-limb `nat_fast`（`#214`/`#229`）与 Arena 266/MT/Windows PGO CI（`#209`–`#211`）。
- **第一轮 P0/P1 审查纠偏 ✅**：`#232`（PR `#253`）、`#234`（PR `#245`）、`#235`+`#236`（PR `#256`，撤回 `#212` 空钩子数据并落盘真证明 `--lazy-proofs`）、`#237`+`#239`（PR `#258`，`MAX_NAT_RESULT_BITS = 1 << 24` 与 `shared-subterm` 退化修复）、`#241`（PR `#264`，`.kproof` 预分配/大小上限与防 OS 栈递归）、PR `#251`（`partial` 签名检查）。
- **Wave-A 全链路健全性与工程门禁大合入（2026-12-09 `dc9d309`→`b4d801d`）✅**：
  - **PR `#272`（`#268`, `dc9d309`）**：封堵 `--serve-kproof` 客户端 `roots` 绕过 `--allowed-axioms`、新增 `--kproof-root <Dir>` 路径沙箱与 `kproof_io` 清洗、统一三路径字面量隐式公理闭包与干净 stdin exit `2`；
  - **PR `#278`（`#266`/`#267`/`#269`/`#270`, `5237e76`）**：整合 Wave-A 内核 soundness（封堵 `LitNat`/`LitStr` 零公理证 `False`、`Eq.refl` 伪造及 `infer`/`quot` 边界）、两阶段 `--lazy-proofs` 与 `extra_theorems` 并发/环检测加固、`.olean.private`/`.olean_lazy` TOCTOU 与 `kproof` 预分配回滚修复、NbE/DefEq/Level/`nbe_gc` `level_buf` 回收与 DAG 加固；
  - **PR `#279`（`#240`, `3dba61d`）**：收紧 CI 质量门禁（`--locked`、`clippy -D warnings`、`fmt`、shell 语法检查纳入 `audit_repo_hygiene.py` 与 `check_repo_docs.py`）、修复 `scripts/check_release_readiness.py`（严格校验 `rev` 代码等价性与真证明 lazy 模式）并清零 `inductive.rs` Clippy 告警；
  - **PR `#280`（`#118`, `33a5b6d`）**：优化 `.olean` Compact Region 零拷贝解码热路径并补齐畸形安全单测（`tests/unit_olean.rs` 扩至 11 项）；
  - **PR `#281`（`#238` + `#173`, `b4d801d`）**：补齐 48C 同机 CP08 vs HEAD A/B 基线（`m5_head_48c_*` + `m5_issue238_48c_cp08_vs_head_ab.json`）、将 `bench_data/budgets/m4_48c_default.json` 收紧至实测 `1.25×`（`p90` 收紧 `87.0×`）、验证全量 **266/266** 语料、刷新 48C 真证明 `--lazy-proofs` 基线（消除 `safe_checked` 负差）、打通 LLVM 23.1.1 三阶段 PGO（定位并规避 `-pgo-instr-select=false` 缺陷）并将 `docs/arena/fast-lean-kernel.yaml` `rev` 锁定至 `33a5b6d717488dd4a20bebd224b11878c0d2539e`（`check_release_readiness.py` **10/10 GO**）。

---

## 二、诚实实测记分板（严格同机 / 同口径 / 全对手 / 含负向结果）

> 完整逐例表见 [`docs/BENCHMARK_HISTORY.md`](./BENCHMARK_HISTORY.md)（权威数据真源：`bench_data/history.jsonl`）。

### 2.1 同机 48C Linux A/B：CP08 (`d394fd4`) vs HEAD (`90810e7`，PR `#281`)
测机：`48c-xeon-5118-linux-x86_64`（2×12C / 48 逻辑核，Xeon Gold 5118），双二进制均在同机 `--release --locked --offline` 构建，`238/238 PASS`（`98/98 bad`, `0` unsound）：

| 模式 | 指标 | CP08 (`d394fd4`) | HEAD (`90810e7`) | 同机变化（诚实利弊） |
| :--- | :--- | ---: | ---: | :--- |
| **4T 并发** (`-j 4 --jobs 8`) | 全集墙钟 | `17.083 s` | `21.438 s` | `+25.5%` 变慢（关键路径 `magma-list-deep-n36`） |
| **4T 串行** (`-j 4 --jobs 1`) | 累计墙钟 / `p50` / `p90` / `p99` | `38.229 s` / `3.61` / `15.62` / `3562.9 ms` | `53.910 s` / `3.64` / `15.16` / `3540.4 ms` | 总墙钟 `+41.0%`；`p90` `-3.0%`；`gf3-matrix-product` **`5.26×`**、`grind-cancel` `1.13×`，但 `magma-list-pair-n21` 退化 **`4.40×`**（`3.56s → 15.68s`，NbE GC 频繁标记开销） |
| **4T 串行** | 全集最大峰值 RSS | `7,992.4 MiB` | **`483.8 MiB`** | **峰值 RSS 暴降 `16.5×` (`-93.9%`)**（`magma-n36` `385.6×`、`gf3` `162.8×`） |
| **4T 串行** (`perf stat`) | `instructions:u`（虚拟时间） | `216.20B` (`36.033 s`) | `335.02B` (`55.836 s`) | `+55.0%` 指令数（GC 换内存的真实代价，待自适应触发阈值调优） |
| **1T 串行** (`-j 1 --jobs 1`) | 累计墙钟 / 最大峰值 RSS | `46.009 s` / `7,989.9 MiB` | `61.084 s` / **`481.2 MiB`** | 墙钟 `+32.8%`，峰值 RSS **`16.6×` 下降 (`-94.0%`)** |

### 2.2 全量 Arena 266 语料与 10 个外部大型正例边界
- **266 路径打包+静态对拍（`90810e7`，48C `--strict-arena -j 4`）**：`scripts/check_arena_266_parity.py --release-manifest bench_data/manifests/issue238-3efc637b/release.sha256` 全绿 **266/266 PASS**（`21.472s`），含 `98/98 bad`、`140/140 good` 与 `28/28` 上游 `static_outcomes` 逐路径精确一致（20 reject / 4 accept / 4 either 保守拒收）。
- **10 个外部大型正例（`bench_data/manifests/issue238-3efc637b/sources.json`）**：
  - **6 个已在独立 Windows 11 桌面试测**（`i5-12400`，`76c9c48`，`--strict-arena -j 4`，`windows-large.json`——**不可与 48C Linux 混比**）：`init`（`14.62s / 614.3 MiB`）、`std`（`21.85s / 962.7 MiB`）、`perf/magma-string-n4`（`14.84s / 388.3 MiB`）、`con-leche`（`238.61s / 7,588.1 MiB` 复测通过）；**负向结果**：`perf/magma-string-pair-n9` 在 `120s` 超时（`4,503.5 MiB`），`cedar`（`904.7 MB`）在 `42.84s` 触达 `9,240.0 MiB` 本地内存护栏；
  - **其余 4 个大库**（`cslib` 2.50 GB、`mathlib` 6.33 GB、`navier-stokes-euler` 1.56 GB、`reachability` 19.0 MB）：已登记摘要与配方，尚未端到端导出实测。

### 2.3 全球 Arena 10 家全量同物理量对照（`90810e7`，4T `instructions:u / 6e9` vs Arena 虚拟时间，45 公共用例）

> **覆盖警示**：仅匹配官方 55 题中的 **45 题**（不含上述 10 个大库）；**10 家全部列示**，重点看 **Heavy ≥50 ms（17 题）**（混合墙钟对照表见 [`docs/BENCHMARK_HISTORY.md`](./BENCHMARK_HISTORY.md) 表 A）：

| 对手内核 | All (45) 胜率 | All 几何平均 / 总耗时比 | **Heavy (17) 胜率** | **Heavy 几何平均 / 总耗时比** | Tiny (21) 几何平均 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `official` | 44/45 (97.8%) | `27.19×` / `3.98×` | 16/17 (94.1%) | **`4.02×` / `3.02×`** | `137.91×` |
| `con-ron` | 43/45 (95.6%) | `19.39×` / `2.77×` | 15/17 (88.2%) | **`2.59×` / `2.03×`** | `107.50×` |
| `nanoda` | 43/45 (95.6%) | `8.67×` / `3.32×` | 15/17 (88.2%) | **`2.64×` / `2.45×`** | `18.66×` |
| `alien` | 33/45 (73.3%) | `6.36×` / `2.91×` | 7/17 (41.2%) | `0.73×` / `2.06×` | `54.16×` |
| `pestka` | 29/45 (64.4%) | `2.23×` / `0.97×` | 4/17 (23.5%) | `0.62×` / `0.71×` | `6.09×` |
| `mathgraph` | 25/45 (55.6%) | `1.47×` / `0.55×` | 4/17 (23.5%) | `0.56×` / `0.46×` | `3.89×` |
| `gruszka` | 24/45 (53.3%) | `1.09×` / `0.29×` | 3/17 (17.6%) | **`0.23×` / `0.22×`** | `4.06×` |
| `kefir` | 27/45 (60.0%) | `0.96×` / `0.26×` | 3/17 (17.6%) | **`0.32×` / `0.25×`** | `2.14×` |
| `rpylean` | 18/45 (40.0%) | `0.77×` / `0.69×` | 3/17 (17.6%) | **`0.20×` / `0.57×`** | `2.53×` |
| `nano-lean` | 14/45 (31.1%) | `0.67×` / `0.30×` | 2/17 (11.8%) | **`0.19×` / `0.20×`** | `2.26×` |

- **真实瓶颈**：Heavy 17 题落后于 `pestka`..`nano-lean` 的核心来源是 4 道重题——`magma-list-deep-n36` (`20.27s` 虚拟)、`grind-field-kernel-cancel` (`10.97s`)、`magma-list-pair-n21` (`7.34s`) 与 `shared-subterm` (`0.84s`)，对应下一步主战场 `#171`（值域 `is_def_eq_val`）与自适应 NbE GC。

### 2.4 真证明 `--lazy-proofs` 48C 刷新基线 & 1T `.olean` 对拍 `leanchecker --fresh`
- **48C 真证明 `--lazy-proofs`（`bench_data/baselines/m5_cp08_olean_lazy_rss.json` @ `90810e7`，4T，24 MiB waves，`end_to_end_streaming_full_proofs_verified`）**：
  - `Init`（668 模块 / 66,150 声明）：`373.4 → 197.4 MiB`（**`-47.1%`**），`safe_checked` `66,020 → 66,091`（**+71 零漏检**），墙钟 `17.87s → 22.21s`（`+24.3%`），`ACCEPTED` ✅
  - `Std`（994 模块 / 111,901 声明）：`533.4 → 282.1 MiB`（**`-47.1%`**），`safe_checked` `111,689 → 111,787`（**+98 零漏检**），墙钟 `26.64s → 35.57s`（`+33.5%`），`ACCEPTED` ✅
  - `Lean`（2,419 模块 / 212,552 声明）：`1,056.4 → 418.4 MiB`（**`-60.4%`**），`safe_checked` `211,469 → 211,584`（**+115 零漏检**），墙钟 `34.75s → 50.71s`（`+45.9%`），`ACCEPTED` ✅
- **同线程 1T vs 1T `.olean` 外部进程墙钟（`issue238_ed31908_win_1t_flk.json` vs `leck`，Windows `ed31908`）**：
  - 4 模块（18,290 闭包声明）：总墙钟 **`1.293s` vs `4.102s`（`3.17×`）**，最大单模块峰值 RSS **`21.7 MiB` vs `62.8 MiB`（`0.35×`）**。

---

## 三、当前在途 PR 与未闭环优先队列（按 P0 → P1 → P2）

### 3.1 当前开放 PR 队列
| PR | 关联 Issue | 角色 | 核心内容 |
| :---: | :---: | :---: | :--- |
| **`#277`** | `#242` | Role-0 | 本单：清理 4 份核心文档漂移、精简 `scripts/` 21 个冗余脚本并落盘巨石文件拆分路线 |
| **`#276`** | `#216` | Role-1 | 更新 `docs/GOLDBACH_INTEGRATION_GUIDE.md` 对齐 `--serve-kproof` 与传递公理闭包 |
| **`#262`** | `#246` | Role-0 | 升级 `--json` 为确定性 `Receipt v1` + 闭合污点单半群 + `--diff-receipt --no-regressions` |
| **`#265`** | `#247` | Role-4 | 内核单守卫变异测试门禁（Guard-Mutation CI，正向健全性 + 防崩溃伪杀双校验） |
| **`#252`** | `#171` | Role-2 | 真值域 `is_def_eq_val` 与紧凑 NbE 引擎（含 `whnf/` 与 `defeq/` 子模块拆分） |
| **`#244`/`#255`/`#260`/`#261`/`#263`** | 性能轨道 | Role-2/1 | NbE GC 批量扫、批量开应用、16B `NameNode`、复合 Level 缓存、值闭包 DAG 缓存（需逐一基于 `b4d801d` 变基并同机 A/B 实测） |

### 3.2 其余未闭环 Issue 路线
- **P1 安全架构与输入锁固**：`#248`（最小 2 层 TCB 隔离：`wasm32-unknown-unknown` 零 I/O 门禁 + `forbid(unsafe_code)` + 禁通配匹配）、`#249`（输入抗歧义：禁重复 JSON 键、拒 olean v3、`O_NOFOLLOW`、`--verify-builtins` 39 原语校验）。
- **P2 工程卫生延后拆分（`#242` 源码阶段）**：
  - Wave-A（`#272`/`#278`）已合入，**`src/kernel/inductive.rs`（8,768L，含 `:3298` `strip_type_annotations` 生产 `dead_code` 与 10 处 `too_many_arguments`）与 `src/kernel/decl.rs`（7,475L）现已解除合并锁，可按 [`docs/ARCHITECTURE_AND_METHODS.md`](./ARCHITECTURE_AND_METHODS.md) 第 4 节优先启动零行为变更拆分**；
  - `src/main.rs`（3,535L）待 `#262` 合入后拆分；`src/kernel/whnf.rs`（8,096L）与 `src/kernel/defeq.rs`（5,847L）与 PR `#252`（`#171`）协同拆分。
- **P2 差分与沙箱**：`#250`（多内核差分仲裁 + `--serve-kproof` Linux Landlock + seccomp 自沙箱，复用 `scripts/fuzz_ndjson_ci.py`）。

---

## 四、各角色领地与唤醒验收命令

| 角色 | 独占代码领地 | 当前主战场 |
| :---: | :--- | :--- |
| **0 号 Lead** | `main`、`src/types.rs`、`Cargo.toml`、`docs/HANDOFF_ROADMAP.md` | 审合 `#277`/`#276`/`#262`/`#265`、推进 `#248`、启动 `inductive.rs`/`decl.rs` 拆分 |
| **1 号 Frontend** | `src/parse/**`、`src/arena/**` | `#216`（PR `#276`）、`#249`（输入抗歧义与内置原语锁固） |
| **2 号 NbE** | `src/kernel/{expr_pool,level,nat_fast,whnf,nbe_gc,defeq,infer}.rs` | `#171`（PR `#252`）+ NbE GC 自适应阈值消除 `magma-list-pair-n21` 退化 |
| **3 号 Inductive** | `src/kernel/{inductive,quot,decl}.rs` | 协助 `inductive.rs`（8,768L）与 `decl.rs`（7,475L）零行为变更子模块拆分 |
| **4 号 RedTeam** | `tests/redteam/**`、`tests/guard_mutation/**`、`docs/audits/**` | `#247`（PR `#265` Guard-Mutation CI）合入与健全性回归 |
| **5 号 Perf** | `src/sched/**`、`benches/**`、`bench_data/**` | 上游 `lean-kernel-arena` PR 递交、`#250` 多内核差分与 Linux 沙箱、4 个剩余大库实测 |
| **J 号 弱模型池** | Issue 白名单单文件（严格禁止刷非必要周边脚本） | 仅接由 0 号签发、直击真实缺陷/门禁的 Tier-B 原子单 |

### 标准唤醒与提交前验证命令
```bash
# 1. Rust 格式、Clippy 零告警与全量测试
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --release --locked

# 2. 仓库卫生、文档链接、YAML、基线 Schema、脚本自检与发布就绪度门禁
python3 scripts/audit_repo_hygiene.py --strict
python3 scripts/check_repo_docs.py
python3 scripts/verify_arena_yaml.py docs/arena/fast-lean-kernel.yaml
python3 scripts/validate_baselines_schema.py --root bench_data --strict
python3 scripts/run_scripts_selftest.py --strict
python3 scripts/check_release_readiness.py --arena bench_data/baselines/m5_head_48c_arena238.json --profile bench_data/baselines/m5_head_48c_profile238_4t.json --yaml docs/arena/fast-lean-kernel.yaml --lazy-rss bench_data/baselines/m5_cp08_olean_lazy_rss.json

# 3. 真实语料与真证明 --lazy-proofs 基线检查
python3 scripts/check_arena_266_parity.py --bin ./target/release/fast-lean-kernel --assets ~/arena-assets --release-manifest bench_data/manifests/issue238-3efc637b/release.sha256
python3 scripts/render_lazy_rss_report.py --input bench_data/baselines/m5_cp08_olean_lazy_rss.json --require-accepted

# 4. 完整数据飞轮与离线 HTML 仪表盘
python3 scripts/flywheel_run.py --bin ./target/release/fast-lean-kernel --tests ~/arena-assets --out-dir /tmp/flk_flywheel --label "Check-$(git rev-parse --short HEAD)" --commit "$(git rev-parse --short HEAD)" --jobs 8 --timeout 120 --baseline-arena bench_data/baselines/m5_head_48c_arena238.json --budget bench_data/budgets/m4_48c_default.json --leaderboard-ref bench_data/baselines/arena_leaderboard_ref.json --json
python3 scripts/render_html_dashboard.py --history bench_data/history.jsonl --profile Base=bench_data/baselines/m3_demo2_48c_profile238.json --profile Wave2a=bench_data/baselines/m4_wave2a_48c_profile238.json --profile CP08=bench_data/baselines/m5_cp08_32c_profile238.json --profile Head48C=bench_data/baselines/m5_head_48c_profile238_4t.json --olean-ours bench_data/baselines/issue238_ed31908_win_1t_flk.json --olean-leck bench_data/baselines/issue238_ed31908_win_1t_leck.json --microbench bench_data/baselines/m4_wave3_48c_microbench.json --leaderboard-ref bench_data/baselines/arena_leaderboard_ref.json -o /tmp/flk_dashboard.html

# 5. 随时喊停留档
bash scripts/checkpoint_backup.sh "checkpoint reason"
```
