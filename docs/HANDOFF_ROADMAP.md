# 续跑留档与下次唤醒 Roadmap (`HANDOFF_ROADMAP.md`)

## 2026-12-11：PR #244 的最新主线兼容更新（待官方审核）

`perf/gc-word-sweep-current` 基于官方 `41d90a1`，仅迁移仍未被 #252 覆盖的 GC 按 word 批量清扫及死 Copy 槽免清零；不覆盖新的弱缓存、根追踪、回收预算或安全门禁。已过 694 项 release 测试（29 项显式忽略）、Clippy 零告警、WASM 纯核构建及 1T/4T 各 266 个 Arena 夹具；其中 98 bad 全拒绝、140 good 全通过，另外 28 个夹具满足退出码契约。

同机一次 A/B：Goldbach 的 7,648 个主证明依赖检查 `961.31 → 794.67 ms`；字符串切片 `2469.60 → 2027.42 ms`；生产 `Init` 内核 `19.583 → 19.049 s`。`Init` RSS 同时 `131.5 → 143.1 MiB`，GF3 小样本也变慢，不能称通用加速或省内存。Goldbach 切片保留全导入 AST，并明确排除 8 个无关备用证明，不代表全模块验证。完整数据与限制见 `bench_data/baselines/nbe_gc_current_word_sweep_ab.json`。这些是本地待审结果；下方 32C 实测和 Arena 发布基线仍固定在各表明示的 `174fbb2`，不将本轮本地测量冒充新发布成绩。

> **用途**：本文件是 `fast-lean-kernel` 项目的**唯一进度事实源（SSOT）与跨会话唤醒记忆**。  
> **对齐基线**：`origin/main @ 174fbb2`（2026-12-09，全仓工程主线闭环：已完成 Wave-A 全量健全性、`#289` NbE GC 性能修复、`#216` Goldbach 接入文档、`#287` KProof DAG 缩减器、`#249` 输入抗歧义与 44 原语锁固、`#248` 最小 2 层 TCB 与 `wasm32` 零 I/O 门禁、`#250` 多内核差分仲裁与 Linux Landlock/seccomp 自沙箱、`#171` 值域 `is_def_eq_val` + 24B `NbeVal`，并在 32C AMD EPYC 9754 上完成三方同机实测与 Arena **10/10 GO** 锁定）。  
> **反形式主义红线**：全体角色（0/1/2/3/4/5/J 号）必须严格遵守 [`docs/agents/ROLE_0_LEAD.md`](./agents/ROLE_0_LEAD.md) 第 3 节与 [`docs/agents/TEAM_CHARTER.md`](./agents/TEAM_CHARTER.md) 铁律 4——**禁止空钩子假验证、禁止跨机混比与隐藏更强对手、禁止累加串行 RSS、禁止刷碎片脚本与零实测合入、负面结果（超时/OOM/回退）必须如实落盘**。

---

## 一、主干实况与里程碑总览（`origin/main @ 174fbb2`）

### 1. 代码库与门禁盘点（实测口径）
| 维度 | 当前实测数值（`origin/main @ 174fbb2`） | 说明 |
| :--- | :--- | :--- |
| **Rust 源码（`src/`）** | **96,992 LOC**（44 个 `.rs` 文件） | `src/lib.rs` 全库 **`#![forbid(unsafe_code)]`** + 非测试禁通配枚举匹配；`wasm32-unknown-unknown --no-default-features` 零 I/O CI 门禁全绿；全仓唯一受控 `unsafe` 位于二进制专属 Linux 沙箱 `src/sandbox_linux.rs`（`audit_repo_hygiene.py` 正则白名单锁死） |
| **Rust 集成与红队测试（`tests/`）** | **49,067 LOC**（26 个 `.rs` 文件） | 含 `redteam_soundness_m4`、`redteam_daemon_m6`（Linux 6.8 Landlock/seccomp 36/36 PASS）、`unit_kproof_*`、`unit_parallel_kernel`、`unit_olean_lazy` 等 |
| **Rust `#[test]` 总数** | **706 条**（`311` 源码内联 + `395` 集成测试，含 `29` 条环境门控 `#[ignore]`） | 默认栈 `cargo test --locked --lib` 与 `cargo test --release --locked` 全绿；`scripts/check_guard_mutation.py --strict` **`57/57 KILLED` (`0` survived)** |
| **直接 Cargo 依赖** | **5 个 crate**（纯核 `--no-default-features` 仅 **4 个**） | `memchr`、`rustc-hash`、`num-bigint`、`num-traits`、可选 `crossbeam-deque`（已彻底移除 `memmap2` 与传递依赖 `libc`；无 `serde`、无 `build.rs`、无 `proc-macro`、`Cargo.lock` 校验和受 `audit_repo_hygiene.py` 审计） |
| **`scripts/` 工具池** | **59 个脚本**（`55` `.py` + `4` `.sh`） | 新增 `kproof_shrink.py`、`fuzz_ndjson_ci.py` 等核心工具；`run_scripts_selftest.py --strict` 与 `check_repo_docs.py` 全绿 |
| **`bench_data/` 受控基线** | **49 个 JSON/JSONL 文件** | `scripts/validate_baselines_schema.py --root bench_data --strict` 全绿（`0 warnings`） |
| **Arena 发布就绪度** | **`10 / 10 GO`**（`rev = 174fbb27...`） | `docs/arena/fast-lean-kernel.yaml` 已锁定代码等价 SHA，`scripts/check_release_readiness.py` 严格全绿 |

### 2. 已合入 `origin/main` 的核心里程碑
- **`M0`–`M4` 与 Wave-A 健全性底座（`dc9d309`→`b4d801d`）✅**：显式栈 Lazy NbE + 调用局部追踪式 `nbe_gc.rs`（`#206`）、6 阶段归纳/嵌套归纳/递归器/商类型校验、加权 `DeclDag` + `MonotonicSessionCache`、`--lazy-proofs` 两阶段流式 CLI（`#172`/`#231`）、`--serve-kproof` 常驻守护（`#207`/`#215`/`#272`）、`u64`-limb `nat_fast`（`#214`/`#229`）、Receipt v1 闭合污点单半群（`#246`/PR `#262`）、Guard-Mutation 57 守卫变异门禁（`#247`/PR `#265`）、Wave-A 健全性加固（PR `#278`）、CI 收紧（`#240`/PR `#279`）、`.olean` 零拷贝热路径（`#118`/PR `#280`）与 48C/Arena 266 对拍基线（`#238`/`#173`/PR `#281`）。
- **全球接管收官波次（2026-12-09 `2292476`→`174fbb2`）✅**：
  - **PR `#289` + PR `#290`（`2292476`→`c0f1532`）**：修复 Wave-A 引入的 O(N²) `levels_due` GC 抖动与 `shared-subterm` 缓存回退，将 32C Arena 238 并发墙钟由 `37.09s` 恢复至 `7.87s` 并建立首个 32C 同机基线；
  - **PR `#276`（关闭 `#216`，`e631be1`）**：对齐 `docs/GOLDBACH_INTEGRATION_GUIDE.md` 与 `--serve-kproof`、`#272` 路径沙箱、`#281` 基线及 `#262` Receipt v1；
  - **PR `#288`（关闭 `#287`，`537cd2a`）**：落地 `scripts/kproof_shrink.py` 精确 `KPRF\x01` 二进制证明包 DAG 缩减器；
  - **PR `#282`（关闭 `#249`，`c520485`）**：输入抗歧义加固（递归拒绝重复 JSON 键、拒收 `.olean` v3、以 `O_NOFOLLOW` 有界常规文件读取取代 `Mmap`）与 `--verify-builtins`（44/44 Lean 4.36.0 内置原语锁固）；
  - **PR `#291`（关闭 `#248`，`ca12823`）**：2 层最小 TCB 隔离——彻底移除 `memmap2` / `libc`（纯核 4 crate）、`src/lib.rs` 全库 `#![forbid(unsafe_code)]` + 101 处枚举通配展开、`wasm32-unknown-unknown --no-default-features` 零 I/O CI 门禁、`Cargo.lock` 校验和与零 `build.rs`/`proc-macro` 审计、`check_guard_mutation.py` 特性透传与 `--verify-builtins` Tier-A 回归检测；
  - **PR `#292`（关闭 `#250`，`0418c0b`）**：多内核 NDJSON 差分仲裁（`scripts/fuzz_ndjson_ci.py` 支持 `official`/`nanoda`/`con-ron`/`flk-*` 多 Oracle 与 `--repro-dir`）+ Linux 纯核自沙箱 `--serve-kproof --sandbox-dir <DIR>`（`src/sandbox_linux.rs` 零新增 crate，支持 x86_64/aarch64 Landlock ABI v1–v4+ 与默认拒绝 seccomp-BPF，`clone3 -> ENOSYS` 兼容 `-j 4`）；
  - **PR `#252`（关闭 `#171`，`174fbb2`）**：值域 `is_def_eq_val` 与紧凑 24B `NbeVal` 引擎（含 `whnf/`、`defeq/` 子模块拆分与默认栈安全迭代化），经 Role-0 拦截并清零全部 11 项 `.olean` / 栈溢出阻塞后通过 6/6 CI 合入主干，在 32C 同机实现 **`3.05×`**（vs CP08）/ **`2.45×`**（vs PR `#289`）并发加速与 **`2.32×`** 指令数下降。

---

## 二、诚实实测记分板（严格同机 / 同口径 / 全对手 / 含负向结果）

> 完整逐例表见 [`docs/BENCHMARK_HISTORY.md`](./BENCHMARK_HISTORY.md)（权威数据真源：`bench_data/history.jsonl`、`bench_data/baselines/m5_pr252_32c_3way_ab.json`）。

### 2.1 同机 32C Linux 三方 A/B：CP08 (`d394fd4`) vs PR `#289` (`2292476`) vs HEAD (`174fbb2`)
测机：`32c-sa5-8xlarge64-linux-x86_64`（16C/32T AMD EPYC 9754，61 GiB RAM，Linux `6.8.0-139-generic`，`rustc 1.100.1`，`perf_event_paranoid = 1`），三份二进制均在同机 `--release --locked --offline` 隔离构建，`238/238 PASS`（`98/98 bad`, `0` unsound）：

| 模式 | 指标 | CP08 (`d394fd4`) | PR `#289` (`2292476`) | **HEAD (`174fbb2`)** | 同机变化（vs CP08 / vs PR `#289`） |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **4T 并发** (`-j 4 --jobs 8`) | 全集墙钟 | `10.084 s` | `8.107 s` | **`3.311 s`** | **`3.05×` 提速** / **`2.45×` 提速** 🟢 |
| **4T 串行** (`-j 4 --jobs 1`) | 累计墙钟 / `p90` / `p99` / Max | `22.510 s` / `10.93` / `1855.2` / `8821.0 ms` | `20.007 s` / `9.57` / `1360.2` / `7414.7 ms` | **`9.367 s`** / `10.54` / **`859.8`** / **`2844.7 ms`** | 累计墙钟 **`2.40×` / `2.14×`**，`p99` **`-53.7%`**，Max **`-67.8%`** 🟢 |
| **4T 串行** | 全集最大峰值 RSS | `7,992.0 MiB` | `628.7 MiB` | **`441.4 MiB`** | **峰值 RSS 暴降 `18.1×` (`-94.5%`)** / 较 PR `#289` 再降 `-29.8%` 🟢 |
| **4T 串行** (`perf stat`) | `instructions:u`（虚拟时间） | `251.65B` (`41.941 s`) | `251.00B` (`41.834 s`) | **`108.35B` (`18.059 s`)** | **`2.32×` 指令数削减**（`-56.9%` / `-56.8%`）🟢 |
| **1T 串行** (`-j 1 --jobs 1`) | 累计墙钟 / 最大峰值 RSS / `instructions:u` | `27.136 s` / `7,989.5 MiB` / `236.89B` | `24.662 s` / `626.2 MiB` / `235.02B` | **`12.291 s`** / **`438.8 MiB`** / **`100.98B` (`16.829 s`)** | 墙钟 **`2.21×` / `2.01×`**，RSS **`18.2×` 下降**，指令数 **`2.35×` 削减** 🟢 |

- **关键重题与诚实回退披露**：
  - 核心大胜：`magma-list-deep-n36` 4T `8.821s → 1.050s`（**`8.40×`**，RSS `145.6×`）、`magma-list-deep-n21` `1.030s → 0.110s`（**`9.33×`**）、`gf3-matrix-product` `3.461s → 0.510s`（**`6.79×`**，RSS `164.6×`）、`ite-taken-branch-bad` `1.371s → 0.567s`（**`2.42×`**）、`grind-field-kernel-cancel` `1.836s → 0.860s`（**`2.14×`**）；
  - **负向/回退如实落盘**：① `good/perf/shared-subterm.ndjson` 较 PR `#289` 退化（`0.012s / 0.09B → 0.271s / 2.35B`，仍快于 CP08 `0.714s` 的 `2.63×`），系值域 `is_def_eq_val` 绕过旧语法级共享子项缓存所致；② `bad/perf/short-circuit-and-bad.ndjson` 4T 墙钟 `0.554s → 0.675s`（尽管指令数降 `-13.1%` 至 `4.46B`）；③ `magma-list-pair-n21` 较 PR `#289` 恢复 `1.56×`（`4.433s → 2.845s`），但仍略慢于 CP08 墙钟 `1.855s`（RSS 仅 `441.4 MiB` vs `1,719.6 MiB`）。

### 2.2 全球 Arena 10 家全量对照（`174fbb2`，45/55 公共用例——全部 10 家公开披露）

> **覆盖警示**：仅匹配官方 55 题中的 **45 题**（不含 10 个外部大型库：`cedar`、`con-leche`、`cslib`、`init`、`magma-string-n4`、`magma-string-pair-n9`、`mathlib`、`navier-stokes-euler`、`reachability`、`std`；6 个已在独立 Windows 试测的记录见 [`docs/BENCHMARK_HISTORY.md`](./BENCHMARK_HISTORY.md)）。

| 对手内核 | 本地 4T 墙钟 (`9.367s`) 胜率 / 几何平均 / 总耗时比 | **同物理量 4T 虚拟 (`18.059s`) 胜率 / 几何平均 / 总耗时比** | **4T 虚拟 Heavy (18) 胜率 / 几何平均 / 总耗时比** | 4T 虚拟 Tiny (23) 几何平均 | 同物理量 1T 虚拟 (`16.829s`) 几何平均 / 总耗时比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `official` | `44/45` · **25.85×** / **25.13×** | `44/45` (`97.8%`) · **21.98×** / **12.46×** | `17/18` (`94.4%`) · **8.06×** / **9.53×** | **56.02×** | **26.81×** / **13.34×** |
| `con-ron` | `44/45` · **18.43×** / **17.48×** | `44/45` (`97.8%`) · **15.67×** / **8.66×** | `17/18` (`94.4%`) · **5.12×** / **6.42×** | **43.85×** | **19.11×** / **9.28×** |
| `nanoda` | `34/45` · **8.24×** / **20.97×** | `35/45` (`77.8%`) · **7.01×** / **10.40×** | `17/18` (`94.4%`) · **5.13×** / **7.73×** | **8.77×** | **8.55×** / **11.13×** |
| `alien` | `42/45` · **6.05×** / **18.36×** | `34/45` (`75.6%`) · **5.14×** / **9.10×** | `8/18` (`44.4%`) · **1.44×** / **6.49×** | **17.60×** | **6.27×** / **9.75×** |
| `pestka` | `34/45` · **2.12×** / **6.13×** | `32/45` (`71.1%`) · **1.80×** / **3.04×** | `8/18` (`44.4%`) · **1.26×** / **2.23×** | **2.44×** | **2.20×** / **3.25×** |
| `mathgraph` | `21/45` · **1.40×** / **3.47×** | `17/45` (`37.8%`) · **1.19×** / **1.72×** | `11/18` (`61.1%`) · **1.10×** / **1.44×** | **1.43×** | **1.45×** / **1.84×** |
| `gruszka` | `15/45` · **1.03×** / **1.84×** | `17/45` (`37.8%`) · `0.88×` / `0.91×` | `4/18` (`22.2%`) · `0.47×` / `0.70×` | **1.50×** | **1.07×** / `0.98×` |
| `kefir` | `21/45` · `0.92×` / **1.63×** | `17/45` (`37.8%`) · `0.78×` / `0.81×` | `6/18` (`33.3%`) · `0.68×` / `0.80×` | `0.84×` | `0.95×` / `0.86×` |
| `rpylean` | `12/45` · `0.73×` / **4.34×** | `10/45` (`22.2%`) · `0.62×` / **2.15×** | `3/18` (`16.7%`) · `0.41×` / **1.81×** | `0.98×` | `0.76×` / **2.30×** |
| `nano-lean` | `9/45` · `0.64×` / **1.90×** | `7/45` (`15.6%`) · `0.55×` / `0.94×` | `4/18` (`22.2%`) · `0.39×` / `0.65×` | `0.77×` | `0.66×` / **1.01×** |

- **格局判断**：本地 4T 墙钟总耗时已领先**全部 10/10 家**；同物理量 4T 虚拟时间下 Heavy 18 题的几何平均与总耗时已反超 **`official`/`con-ron`/`nanoda`/`alien`/`pestka`/`mathgraph` 6 家**（总耗时同时领先 `rpylean` `2.15×`），同物理量 1T 虚拟总耗时领先 **8/10 家**（含 `nano-lean` `1.01×`），但 Heavy 几何平均仍落后于 `gruszka`/`kefir`/`rpylean`/`nano-lean`（主要差距在 `grind-field-kernel-cancel`、`magma-list-pair-n21`、`magma-list-deep-n36`、`shared-subterm` 四题）。

### 2.3 真证明 `--lazy-proofs` 32C 刷新基线（Lean 4.36.0，`-j 4`，24 MiB waves）
权威基线：`bench_data/baselines/m5_head_32c_olean_lazy_rss.json`（`end_to_end_streaming_full_proofs_verified`，`unsound = []`）：
- `Init`（668 模块 / 66,150 声明）：Eager **`7.296s / 389.1 MiB`** → Lazy **`9.901s / 197.5 MiB`**（RSS **`-49.2%`**，墙钟 `+35.7%`），`safe_checked` `66,020 → 66,091`（+71 零漏检），`ACCEPTED` ✅（附加 `--verify-builtins` 44/44 原语校验仅 **`7.303s / 390.0 MiB`**，开销 `<0.1%`）
- `Std`（994 模块 / 111,901 声明）：Eager **`11.618s / 504.7 MiB`** → Lazy **`17.122s / 258.8 MiB`**（RSS **`-48.7%`**，墙钟 `+47.4%`），`safe_checked` `111,689 → 111,787`（+98 零漏检），`ACCEPTED` ✅
- `Lean`（2,419 模块 / 212,552 声明）：Eager **`15.204s / 972.6 MiB`** → Lazy **`22.824s / 430.8 MiB`**（RSS **`-55.7%`**，墙钟 `+50.1%`），`safe_checked` `211,469 → 211,584`（+115 零漏检），`ACCEPTED` ✅
- 同机 Eager 墙钟较 PR `#289` 提速 **`1.36×–1.43×`**（`Init` `10.47→7.30s`、`Std` `15.77→11.62s`、`Lean` `20.66→15.20s`）；`bench_data/budgets/m5_32c_default.json` 已收紧至 `max_total_wall_s = 11.709s`、`max_p99_ms = 1074.7ms`（仅 7 例 `> 500ms`）。

---

## 三、当前开放队列与下一步可选方向

### 3.1 当前 GitHub 开放看板（工程类 Issue 已清零）
- **Open Issues（仅 1 条文档追踪单）**：`#123`（历史里程碑总评战报，无工程阻塞；`#171`/`#216`/`#248`/`#249`/`#250`/`#287` 已全部闭环关闭）。
- **Open Optional Perf PRs（4 条 `AaronZhu-dev` 探索分支，均需基于 `174fbb2` 变基并同机实测决定取舍）**：

| PR | 状态 | 核心内容 | Role-0 处置建议 |
| :---: | :---: | :--- | :--- |
| **`#263`** | DRAFT | 跨新环境复用值闭包 DAG 证明（`perf/value-closure-dag-cache`） | **最高优先**：直击 `174fbb2` 上 `shared-subterm` (`0.271s`) 与 `magma-list-pair-n21` (`2.845s`) 剩余瓶颈 |
| **`#244`** | OPEN | 批量 NbE GC 扫掠与有界标记队列（`perf/gc-mark-on-enqueue`） | 中优先：需变基至 `174fbb2` 校验与新 24B `NbeVal` GC 的正交收益 |
| **`#255`** | OPEN | 批量开应用、复用展开体与紧凑值（`perf/batched-open-applications`） | 需先比对与 `#171` (`174fbb2`) 已有紧凑值的重叠度，剔除重复项后再测 |
| **`#260`** | DRAFT | 共享名字组件并压缩 `NameNode` 至 16B（`perf/compact-name-components`） | 内存与大型 `.olean` 加载优化项，按需变基评估 |

### 3.2 后续高价值可选轨道（按优先级）
1. **向 `leanprover/lean-kernel-arena` 正式递交上游 PR**：直接复制 [`docs/arena/fast-lean-kernel.yaml`](./arena/fast-lean-kernel.yaml)（`rev = 174fbb27...`，10/10 GO），参见 [`docs/arena/SUBMISSION_CHECKLIST.md`](./arena/SUBMISSION_CHECKLIST.md)。
2. **冲击 Arena 顶尖梯队（`gruszka`/`kefir`/`nano-lean`）**：基于 `174fbb2` 评估 `#263`（修复 `shared-subterm` 0.271s→~0.01s）与 `grind-field-kernel-cancel` / `magma-list-pair-n21` 专项优化。
3. **10 个外部大型正例端到端攻克**：修复 `cedar`（内存护栏）与 `magma-string-pair-n9`（120s 超时）并补齐 `cslib`/`mathlib`/`navier-stokes-euler`/`reachability` 实测。
4. **巨石文件工程拆分（`#242` 延续）**：`src/kernel/inductive.rs` 与 `src/kernel/decl.rs` 零行为变更子模块拆分（参见 [`docs/ARCHITECTURE_AND_METHODS.md`](./ARCHITECTURE_AND_METHODS.md)）。

---

## 四、各角色领地与唤醒验收命令

| 角色 | 独占代码领地 | 推荐下一阶段主战场 |
| :---: | :--- | :--- |
| **0 号 Lead** | `main`、`src/types.rs`、`Cargo.toml`、`docs/HANDOFF_ROADMAP.md` | 上游 `lean-kernel-arena` PR 递交、审合变基后的性能 PR 与巨石文件拆分 |
| **1 号 Frontend** | `src/parse/**`、`src/arena/**` | `#260` 16B `NameNode` 评估、大文件（`cedar`/`mathlib`）流式解析内存优化 |
| **2 号 NbE** | `src/kernel/{expr_pool,level,nat_fast,whnf,nbe_gc,defeq,infer}*` | 基于 `174fbb2` 变基 `#263` 修复 `shared-subterm`，攻克 `magma-list-pair-n21` / `grind-cancel` |
| **3 号 Inductive** | `src/kernel/{inductive,quot,decl}.rs` | `inductive.rs` / `decl.rs` 零行为变更子模块拆分 |
| **4 号 RedTeam** | `tests/redteam/**`、`tests/guard_mutation/**`、`docs/audits/**` | 扩展 `fuzz_ndjson_ci.py` 多 Oracle 长跑与 `kproof_shrink.py` 自动化回归 |
| **5 号 Perf** | `src/sched/**`、`benches/**`、`bench_data/**` | 剩余 4 个 Arena 大库导出实测与 32C/PGO 赛马对比 |
| **J 号 弱模型池** | Issue 白名单单文件（严格禁止刷非必要周边脚本） | 仅接由 0 号签发、直击真实缺陷/门禁的 Tier-B 原子单 |

### 标准唤醒与提交前验证命令
```bash
# 1. Rust 格式、Clippy 零告警、wasm32 零 I/O 门禁与全量测试
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo check --target wasm32-unknown-unknown --no-default-features --lib --locked
cargo test --release --locked

# 2. 仓库卫生、文档链接、YAML、基线 Schema、预算、脚本自检与 10/10 发布就绪度门禁
python3 scripts/audit_repo_hygiene.py --strict
python3 scripts/check_repo_docs.py
python3 scripts/verify_arena_yaml.py docs/arena/fast-lean-kernel.yaml
python3 scripts/validate_baselines_schema.py --root bench_data --strict
python3 scripts/check_perf_budget.py bench_data/baselines/m5_head_32c_profile238_4t.json bench_data/budgets/m5_32c_default.json
python3 scripts/run_scripts_selftest.py --strict
python3 scripts/check_release_readiness.py --arena bench_data/baselines/m5_head_32c_arena238.json --profile bench_data/baselines/m5_head_32c_profile238_4t.json --yaml docs/arena/fast-lean-kernel.yaml --lazy-rss bench_data/baselines/m5_head_32c_olean_lazy_rss.json

# 3. 守卫变异门禁、真实语料对拍与真证明 --lazy-proofs 基线检查
python3 scripts/check_guard_mutation.py --jobs 8 --strict
python3 scripts/check_arena_266_parity.py --bin ./target/release/fast-lean-kernel --assets ~/arena-assets --release-manifest bench_data/manifests/issue238-3efc637b/release.sha256
python3 scripts/render_lazy_rss_report.py --input bench_data/baselines/m5_head_32c_olean_lazy_rss.json --require-accepted

# 4. 完整数据飞轮与离线 HTML 仪表盘
python3 scripts/flywheel_run.py --bin ./target/release/fast-lean-kernel --tests ~/arena-assets --out-dir /tmp/flk_flywheel --label "Check-$(git rev-parse --short HEAD)" --commit "$(git rev-parse --short HEAD)" --jobs 8 --timeout 120 --baseline-arena bench_data/baselines/m5_head_32c_arena238.json --budget bench_data/budgets/m5_32c_default.json --leaderboard-ref bench_data/baselines/arena_leaderboard_ref.json --json
python3 scripts/render_html_dashboard.py --history bench_data/history.jsonl --profile Base=bench_data/baselines/m3_demo2_48c_profile238.json --profile CP08=bench_data/baselines/m5_cp08_32c_profile238.json --profile Head32C=bench_data/baselines/m5_head_32c_profile238_4t.json --olean-ours bench_data/baselines/issue238_ed31908_win_1t_flk.json --olean-leck bench_data/baselines/issue238_ed31908_win_1t_leck.json --microbench bench_data/baselines/m4_wave3_48c_microbench.json --leaderboard-ref bench_data/baselines/arena_leaderboard_ref.json -o /tmp/flk_dashboard.html

# 5. 随时喊停留档
bash scripts/checkpoint_backup.sh "checkpoint reason"
```
