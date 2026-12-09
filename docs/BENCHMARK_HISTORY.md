# `fast-lean-kernel` Benchmark History (SSOT Ledger)

> Canonical data source: `bench_data/history.jsonl`. Every entry is measured on real hardware with `bad.UNSOUND_FALSE_ACCEPT == 0`.
> Cross-machine rows (e.g., `48c-linux-x86_64` / `48c-xeon-5118-linux-x86_64` vs `32c-sa5-8xlarge64-linux-x86_64`) reflect different single-core IPC and clock rates and must **never** be compared directly as code deltas; use the same-machine A/B section below for true code comparisons.

## Arena 238 & `.olean.private` Milestone Ledger

| Timestamp (UTC) | Label | Commit | Host | Arena 238 (`bad`/`unsound`/`good`) | Arena Wall | `p50` / `p90` | `Init.Prelude` (8T vs `leck --fresh`) | `Init.Core` (8T vs `leck --fresh`) |
| :--- | :--- | :---: | :--- | :---: | ---: | :---: | :---: | :---: |
| `2026-12-08T03:15:00Z` | `M3-Demo2-48c-baseline` | `93dcc35` | `48c-linux-x86_64` | `98 / 0 / 140` ✅ | `60.04s` | `5.04ms / 1042.7ms` | `0.109s` vs `0.72s` (**6.61×**) | `0.176s` vs `1.05s` (**5.97×**) |
| `2026-12-08T04:11:12Z` | `M4-Infra-Flywheel-48c` | `cedc9a1` | `48c-linux-x86_64` | `98 / 0 / 140` ✅ | `62.53s` | `4.89ms / 1222.0ms` | — | — |
| `2026-12-08T06:31:01Z` | `M4-Wave1-48c` | `a3d5954` | `48c-linux-x86_64` | `98 / 0 / 140` ✅ | `62.60s` | `2.15ms / 180.9ms` | — | — |
| `2026-12-08T10:30:13Z` | `M4-Wave2a-48c` | `96990a9` | `48c-linux-x86_64` | `98 / 0 / 140` ✅ | `26.46s` | `2.33ms / 28.7ms` | `0.068s` vs `0.715s` (**10.51×**) | `0.112s` vs `1.064s` (**9.50×**) |
| `2026-12-08T13:08:49Z` | `M4-Wave2b-32c` | `239e9ca` | `32c-sa5-8xlarge64-linux-x86_64` | `98 / 0 / 140` ✅ | `8.59s` | `1.24ms / 12.8ms` | — | — |
| `2026-12-08T15:34:34Z` | `M5-Checkpoint08-32c` | `d394fd4` | `32c-sa5-8xlarge64-linux-x86_64` | `98 / 0 / 140` ✅ | `8.78s` | `1.28ms / 11.5ms` | — | — |
| `2026-12-09T05:59:08Z` | `M5-CP08-48c-same-machine` | `d394fd4` | `48c-xeon-5118-linux-x86_64` | `98 / 0 / 140` ✅ | `17.08s` (`-j 4`, 8 jobs) | `3.61ms / 15.6ms` | — | — |
| `2026-12-09T05:59:29Z` | `M5-WaveA-118-48c-same-machine` | `90810e7` | `48c-xeon-5118-linux-x86_64` | `98 / 0 / 140` ✅ | `21.44s` (`-j 4`, 8 jobs) | `3.64ms / 15.2ms` | — | — |
| `2026-12-09T14:23:00Z` | `M5-PR289-32c-same-machine` | `2292476` | `32c-sa5-8xlarge64-linux-x86_64` | `98 / 0 / 140` ✅ | **`7.87s`** (`-j 4`, 8 jobs) | `2.37ms / 9.93ms` | — | — |

---

## Canonical Same-Machine 32C Linux A/B: CP08 (`d394fd4`) vs HEAD (`2292476`, PR #289)

> **Supersedes the archived `90810e7` 48C snapshot below**: `90810e7` was measured on a pre-merge local branch before Wave-A (`5237e76`) landed; actual merged `5237e76..75558fd` suffered O(N²) `levels_due` GC thrashing (`37.09s` parallel on 32C, `99.50B` instructions on `magma-list-pair-n21`) and a `shared-subterm` cache-harvest regression (`34.8×` slower). PR #289 (`2292476`) fixed all three regressions and is verified directly on the merged `origin/main` SHA below.

- **Host**: `32c-sa5-8xlarge64-linux-x86_64` (16C/32T AMD EPYC 9754, 61 GiB RAM, Ubuntu 24.04 Linux x86_64, `rustc 1.100.1`, `perf_event_paranoid = 1`).
- **Binaries**: All three built on this exact host via `cargo build --release --locked --offline` in isolated target directories:
  - CP08 (`d394fd407218`): SHA-256 `a770ad2f58986406ce1cf51ce0d086606d2a9d8d64f7241d74437113d9e96076`
  - Pre-PR#289 Wave-A HEAD (`75558fd16c68`): SHA-256 `c49045cce16a58ba71a84d02b1074d1eafa67082a15b9910998eaa4724465746`
  - **HEAD (`229247660fee`, PR #289)**: SHA-256 `ad710966172d76ed8505559e78d79916a02bc1f507ce5b6054ccd111f0501498`
- **Canonical Artifacts**:
  - Structured 238-case A/B report: `bench_data/baselines/m5_pr289_32c_cp08_vs_head_ab.json`
  - HEAD 4T parallel (`jobs=8`): `bench_data/baselines/m5_head_32c_arena238.json`
  - HEAD 4T sequential (`jobs=1`): `bench_data/baselines/m5_head_32c_profile238_4t.json`
  - HEAD 1T sequential (`jobs=1`): `bench_data/baselines/m5_head_32c_profile238_1t.json`
  - Tightened 32C budget (`1.25×` headroom): `bench_data/budgets/m5_32c_default.json`
  - Lean 4.36.0 `.olean` eager vs lazy RSS (`Init`/`Std`/`Lean`): `bench_data/baselines/m5_head_32c_olean_lazy_rss.json`

### Suite-Level A/B Summary (Same-Machine 32C AMD EPYC 9754, 238/238 PASS, 0 Unsound)

| Mode | Metric | CP08 (`d394fd4`) | Pre-PR#289 (`75558fd`) | **HEAD (`2292476`)** | Delta (`2292476` vs CP08) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **4T Parallel** (`--threads 4 --jobs 8`) | Full-suite wall | `9.909 s` | `37.088 s` | **`7.866 s`** | **`1.26×` faster** (**`4.71×`** vs `75558fd`) 🟢 |
| **4T Sequential** (`--threads 4 --jobs 1`) | Total wall | `22.732 s` | `57.118 s` | **`19.859 s`** | **`-12.6%` faster** (`1.14×`) 🟢 |
| **4T Sequential** | P50 / P90 / P99 / Max | `2.30 / 10.91 / 1918.8 / 8982.2 ms` | `1.91 / 9.29 / 1820.4 / 35233.5 ms` | **`2.37 / 9.93 / 1351.6 / 7281.3 ms`** | P90 **`-9.0%`**, P99 **`-29.6%`**, Max **`-18.9%`** 🟢 |
| **4T Sequential** | Suite Max Peak RSS | `7991.9 MiB` | `422.5 MiB` | **`628.7 MiB`** | **`12.7×` lower peak RSS** (`-92.1%`) 🟢 |
| **4T Sequential** (`perf` pass) | Total `instructions:u` (`virtual s`) | `249.67B` (`41.612 s`) | — | **`251.07B` (`41.846 s`)** | `+0.56%` instructions (near parity at `12.7×` lower RSS) |
| **1T Sequential** (`--threads 1 --jobs 1`) | Total wall | `27.485 s` | — | **`24.440 s`** | **`-11.1%` faster** (`1.12×`) 🟢 |
| **1T Sequential** | Suite Max Peak RSS | `7989.8 MiB` | — | **`626.2 MiB`** | **`12.8×` lower peak RSS** (`-92.2%`) 🟢 |
| **1T Sequential** (`perf` pass) | Total `instructions:u` (`virtual s`) | `236.90B` (`39.483 s`) | — | **`235.00B` (`39.167 s`)** | **`-0.80%` fewer instructions** 🟢 |

### Key-Case Same-Machine 32C A/B (CP08 `d394fd4` → HEAD `2292476`, 4T & 1T)

| Case | 4T Wall: CP08 → HEAD | 4T Speedup | 4T Peak RSS: CP08 → HEAD | 4T RSS Drop | 4T Instructions: CP08 → HEAD | 1T Wall: CP08 → HEAD |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: |
| `good/perf/magma-list-deep-n36.ndjson` | `8.982s → 7.281s` | **1.23×** 🟢 | `7991.9 → 73.1 MiB` | **109.3×** 🟢 | `86.02B → 87.83B` | `8.996s → 7.449s` |
| `good/perf/magma-list-pair-n21.ndjson` | `1.919s → 4.540s` | `0.42×` (vs `35.23s` pre-PR#289: **7.76×** 🟢) | `1719.3 → 628.7 MiB` | **2.7×** 🟢 | `17.27B → 24.35B` | `1.914s → 4.608s` |
| `good/perf/gf3-matrix-product.ndjson` | `3.461s → 0.507s` | **6.82×** 🟢 | `3752.2 → 22.4 MiB` | **167.8×** 🟢 | `17.69B → 4.52B` | `3.394s → 0.515s` |
| `good/perf/grind-field-kernel-cancel.ndjson` | `1.805s → 1.288s` | **1.40×** 🟢 | `1000.8 → 50.4 MiB` | **19.9×** 🟢 | `52.22B → 58.13B` | `5.870s → 5.028s` |
| `bad/perf/ite-taken-branch-bad.ndjson` | `1.336s → 1.352s` | `0.99×` | `613.2 → 90.5 MiB` | **6.8×** 🟢 | `15.09B → 16.14B` | `1.438s → 1.433s` |
| `good/perf/magma-list-deep-n21.ndjson` | `1.056s → 0.819s` | **1.29×** 🟢 | `915.9 → 34.0 MiB` | **27.0×** 🟢 | `9.96B → 10.15B` | `1.085s → 0.825s` |
| `bad/perf/proj-applied-struct-arg-bad.ndjson` | `0.594s → 0.799s` | `0.74×` | `745.3 → 512.1 MiB` | **1.5×** 🟢 | `14.34B → 19.79B` | `0.466s → 0.715s` |
| `bad/perf/unfold-before-literal-bad.ndjson` | `0.448s → 0.654s` | `0.69×` | `252.6 → 183.4 MiB` | **1.4×** 🟢 | `4.69B → 6.06B` | `0.445s → 0.650s` |
| `bad/perf/short-circuit-and-bad.ndjson` | `0.479s → 0.565s` | `0.85×` | `340.0 → 96.5 MiB` | **3.5×** 🟢 | `5.15B → 5.13B` | `0.547s → 0.637s` |
| `bad/perf/proj-applied-struct-bad.ndjson` | `0.297s → 0.391s` | `0.76×` | `252.8 → 158.1 MiB` | **1.6×** 🟢 | `2.59B → 3.39B` | `0.292s → 0.394s` |
| `good/perf/magma-list-pair-n7.ndjson` | `0.213s → 0.294s` | `0.72×` | `178.3 → 99.9 MiB` | **1.8×** 🟢 | `1.85B → 2.28B` | `0.208s → 0.295s` |
| `good/perf/grind-ring-5.ndjson` | `0.357s → 0.404s` | `0.89×` | `31.0 → 30.5 MiB` | `1.0×` | `6.41B → 6.13B` | `0.684s → 0.643s` |
| `good/perf/shared-subterm.ndjson` | `0.721s → 0.012s` | **60.95×** 🟢 | `7.0 → 7.8 MiB` | `0.9×` | `7.70B → 0.09B` | `0.694s → 0.011s` |
| `good/perf/ite-taken-branch.ndjson` | `0.098s → 0.064s` | **1.54×** 🟢 | `17.8 → 17.8 MiB` | `1.0×` | `1.41B → 1.05B` | `0.184s → 0.136s` |
| `good/init-prelude.ndjson` | `0.039s → 0.032s` | **1.21×** 🟢 | `14.8 → 16.5 MiB` | `0.9×` | `0.65B → 0.53B` | `0.089s → 0.070s` |

### 10-Checker Arena Leaderboard (`2292476`, 4T, 45 Common Cases — **45/45 vs `official`**)

| Checker | Local 4T Wall Wins / Geomean / Total | Same-Metric Virtual (`instructions:u / 6e9`) Wins / Geomean / Total | Virtual Heavy (17) Wins / Geomean | Virtual Tiny (23) Wins / Geomean |
| :--- | :---: | :---: | :---: | :---: |
| `official` | **`45 / 45` (`100.0%`)** · **24.21×** / **11.48×** | **`45 / 45` (`100.0%`)** · **20.20×** / **5.33×** | `17 / 17` (`100.0%`) · **6.05×** | `23 / 23` (`100.0%`) · **60.21×** |
| `con-ron` | **`45 / 45` (`100.0%`)** · **17.26×** / **7.98×** | **`45 / 45` (`100.0%`)** · **14.40×** / **3.71×** | `17 / 17` (`100.0%`) · **3.82×** | `23 / 23` (`100.0%`) · **47.13×** |
| `nanoda` | `35 / 45` (`77.8%`) · **7.72×** / **9.57×** | `37 / 45` (`82.2%`) · **6.44×** / **4.45×** | `17 / 17` (`100.0%`) · **3.83×** | `16 / 23` (`69.6%`) · **9.42×** |
| `alien` | `41 / 45` (`91.1%`) · **5.67×** / **8.38×** | `34 / 45` (`75.6%`) · **4.73×** / **3.89×** | `7 / 17` (`41.2%`) · **1.02×** | `23 / 23` (`100.0%`) · **18.92×** |
| `pestka` | `32 / 45` (`71.1%`) · **1.98×** / **2.80×** | `33 / 45` (`73.3%`) · **1.65×** / **1.30×** | `7 / 17` (`41.2%`) · `0.86×` | `23 / 23` (`100.0%`) · **2.62×** |
| `mathgraph` | `17 / 45` (`37.8%`) · **1.31×** / **1.59×** | `12 / 45` (`26.7%`) · **1.09×** / `0.74×` | `5 / 17` (`29.4%`) · `0.85×` | `6 / 23` (`26.1%`) · **1.54×** |
| `gruszka` | `13 / 45` (`28.9%`) · `0.97×` / `0.84×` | `18 / 45` (`40.0%`) · `0.81×` / `0.39×` | `4 / 17` (`23.5%`) · `0.34×` | `13 / 23` (`56.5%`) · **1.61×** |
| `kefir` | `19 / 45` (`42.2%`) · `0.86×` / `0.74×` | `16 / 45` (`35.6%`) · `0.72×` / `0.34×` | `5 / 17` (`29.4%`) · `0.50×` | `10 / 23` (`43.5%`) · `0.91×` |
| `rpylean` | `10 / 45` (`22.2%`) · `0.69×` / **1.98×** | `10 / 45` (`22.2%`) · `0.57×` / `0.92×` | `3 / 17` (`17.6%`) · `0.31×` | `7 / 23` (`30.4%`) · **1.05×** |
| `nano-lean` | `8 / 45` (`17.8%`) · `0.60×` / `0.87×` | `5 / 45` (`11.1%`) · `0.50×` / `0.40×` | `2 / 17` (`11.8%`) · `0.29×` | `3 / 23` (`13.0%`) · `0.83×` |

### Verified Lean 4.36.0 `.olean` + `.olean.private` Lazy Proof-Reclamation RSS (`2292476`, 32C, `-j 4`)

Canonical baseline: `bench_data/baselines/m5_head_32c_olean_lazy_rss.json` (`32c-sa5-8xlarge64-linux-x86_64`, `--threads 4`, `--wave-budget-mib 24`, full proof verification `ACCEPTED`, `unsound = []`, Guard-Mutation CI `57/57 KILLED`):

| Closure | Modules / Decls | Waves | Theorems Verified & Stripped | `safe_checked` (Eager → Lazy) | Eager Peak RSS | Lazy Peak RSS | RSS Drop | Exprs Reclaimed | Eager Wall → Lazy Wall |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `Init` | `668 / 66,150` | `16` | `45,588` | `66,020 → 66,091` (**+71**) ✅ | `397.3 MiB` | `191.3 MiB` | **-51.8%** | `81.5%` | `10.47s → 13.65s` (`+30.5%`) |
| `Std` | `994 / 111,901` | `27` | `76,428` | `111,689 → 111,787` (**+98**) ✅ | `519.2 MiB` | `276.8 MiB` | **-46.7%** | `77.1%` | `15.77s → 21.97s` (`+39.3%`) |
| `Lean` | `2,419 / 212,552` | `70` | `89,752` | `211,469 → 211,584` (**+115**) ✅ | `1089.6 MiB` | `420.9 MiB` | **-61.4%** | `64.3%` | `20.66s → 31.49s` (`+52.4%`) |

- **32C Budget (`bench_data/budgets/m5_32c_default.json`)**: Extracted at `1.25×` headroom (`max_total_wall_s = 24.825 s`, `max_p90_ms = 12.412 ms`, `max_p99_ms = 1689.545 ms`, `10` per-case caps `> 500 ms`); `2292476` passes both `m5_32c_default.json` and `m4_48c_default.json` with **0 violations**.

---

## Archived Same-Machine 48C Linux A/B: CP08 (`d394fd4`) vs Pre-Wave-A Local Branch (`90810e7`, Issue #238)

- **Host**: `48c-xeon-5118-linux-x86_64` (2×12C / 48 logical CPUs, Intel Xeon Gold 5118 @ 2.30 GHz, Linux x86_64).
- **Binaries**: Both built on this exact host via `cargo build --release --locked --offline` in isolated target directories:
  - CP08 (`d394fd407218`): SHA-256 `d880c9b9e181f57253dada67849d7d651d0d1d4f786a7604c8d435b6f7e88735`
  - HEAD (`90810e721efe`): SHA-256 `e7363a4cc1efe5f9bba6b7a4157d1329356c32f4dd6710479d54ca8828a9e165`
- **Artifacts**:
  - Structured A/B report: `bench_data/baselines/m5_issue238_48c_cp08_vs_head_ab.json`
  - HEAD 4T parallel (`jobs=8`): `bench_data/baselines/m5_head_48c_arena238.json`
  - HEAD 4T sequential (`jobs=1`): `bench_data/baselines/m5_head_48c_profile238_4t.json`
  - HEAD 1T sequential (`jobs=1`): `bench_data/baselines/m5_head_48c_profile238_1t.json`
- **Measurement Methodology**:
  - **Wall time & Peak RSS**: `scripts/profile_slowest.py` with `--strict-arena --jobs 1 --timeout 120` (GNU `/usr/bin/time %M`, ~0.6 ms wrapper overhead) for both `--threads 1` and `--threads 4`, plus `scripts/run_arena_bench.py` (`--threads 4 --jobs 8 --timeout 120`) for parallel throughput.
  - **Hardware Instructions (`perf stat`)**: `perf_event_paranoid = 2` allows user-space `instructions:u` with 100% counter coverage and 0 measurement errors across all 238 cases. Because wrapping each process in native `perf stat` adds ~15.5 ms of startup overhead on tiny cases (inflating `p50` from `3.6 ms` to `18.4 ms`), hardware instruction counts were collected in a separate paired `--perf-instructions` pass rather than polluting the clean wall-time baselines.

### Suite-Level A/B Summary (Same-Machine 48C Linux, 238/238 PASS, 0 Unsound)

| Mode | Metric | CP08 (`d394fd4`) | HEAD (`90810e7`) | Delta (HEAD vs CP08) |
| :--- | :--- | ---: | ---: | :--- |
| **4T Parallel** (`--threads 4 --jobs 8`) | Full-suite wall | `17.083 s` | `21.438 s` | **+25.5% slower** (`0.80×`; critical path = `magma-list-deep-n36`) |
| **4T Sequential** (`--threads 4 --jobs 1`) | Total wall | `38.229 s` | `53.910 s` | **+41.0% slower** (`0.71×`) |
| **4T Sequential** | P50 / P90 / P99 / Max | `3.61 / 15.62 / 3562.9 / 15845.4 ms` | `3.64 / 15.16 / 3540.4 / 19260.9 ms` | P50 flat; P90 `-3.0%`; P99 `-0.6%`; Max `+21.5%` |
| **4T Sequential** | Suite Max Peak RSS | `7992.4 MiB` | `483.8 MiB` | **16.5× lower peak RSS** (`-93.9%`) |
| **4T Sequential** (`perf` pass) | Total `instructions:u` (`virtual s`) | `216.20B` (`36.033 s`) | `335.02B` (`55.836 s`) | `+55.0%` instructions |
| **1T Sequential** (`--threads 1 --jobs 1`) | Total wall | `46.009 s` | `61.084 s` | **+32.8% slower** (`0.75×`) |
| **1T Sequential** | P50 / P90 / P99 / Max | `3.28 / 19.83 / 4728.8 / 15823.0 ms` | `3.28 / 19.15 / 10644.4 / 19621.2 ms` | P50 flat; P90 `-3.4%`; P99 `+125%` (`grind-cancel` -> `magma-pair-n21`); Max `+24.0%` |
| **1T Sequential** | Suite Max Peak RSS | `7989.9 MiB` | `481.2 MiB` | **16.6× lower peak RSS** (`-94.0%`) |
| **1T Sequential** (`perf` pass) | Total `instructions:u` (`virtual s`) | `205.14B` (`34.189 s`) | `316.54B` (`52.756 s`) | `+54.3%` instructions |

### Key-Case Same-Machine A/B (4T & 1T Wall, Peak RSS, and Hardware Instructions)

| Case | 4T Wall: CP08 → HEAD | 4T Speedup | 4T Peak RSS: CP08 → HEAD | 4T RSS Drop | 4T Instructions: CP08 → HEAD | 1T Wall: CP08 → HEAD |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: |
| `good/perf/magma-list-deep-n36.ndjson` | `15.845s → 19.261s` | `0.82×` 🔴 | `7992.4 → 20.7 MiB` | **385.6×** 🟢 | `73.54B → 121.61B` | `15.823s → 19.621s` |
| `good/perf/magma-list-pair-n21.ndjson` | `3.563s → 15.678s` | `0.23×` 🔴 | `1719.7 → 483.8 MiB` | **3.6×** 🟢 | `14.61B → 44.02B` | `3.197s → 13.566s` |
| `good/perf/gf3-matrix-product.ndjson` | `4.958s → 0.942s` | **5.26×** 🟢 | `3752.2 → 23.1 MiB` | **162.8×** 🟢 | `13.44B → 4.31B` | `4.729s → 1.109s` |
| `good/perf/grind-field-kernel-cancel.ndjson` | `3.055s → 2.708s` | **1.13×** 🟢 | `1002.2 → 21.9 MiB` | **45.9×** 🟢 | `44.88B → 65.80B` | `10.104s → 10.644s` |
| `bad/perf/ite-taken-branch-bad.ndjson` | `2.380s → 3.540s` | `0.67×` 🔴 | `614.9 → 31.7 MiB` | **19.4×** 🟢 | `14.10B → 21.99B` | `2.451s → 3.635s` |
| `good/perf/magma-list-deep-n21.ndjson` | `1.756s → 2.111s` | `0.83×` 🔴 | `916.5 → 12.8 MiB` | **71.6×** 🟢 | `8.54B → 13.63B` | `1.829s → 2.126s` |
| `bad/perf/proj-applied-struct-arg-bad.ndjson` | `0.928s → 1.836s` | `0.51×` 🔴 | `746.0 → 401.2 MiB` | **1.9×** 🟢 | `13.09B → 24.43B` | `0.771s → 1.569s` |
| `bad/perf/unfold-before-literal-bad.ndjson` | `0.781s → 1.646s` | `0.47×` 🔴 | `252.8 → 140.8 MiB` | **1.8×** 🟢 | `4.28B → 7.71B` | `0.748s → 1.633s` |
| `bad/perf/short-circuit-and-bad.ndjson` | `0.790s → 1.639s` | `0.48×` 🔴 | `340.9 → 58.8 MiB` | **5.8×** 🟢 | `4.62B → 7.18B` | `0.911s → 1.646s` |
| `bad/perf/proj-applied-struct-bad.ndjson` | `0.493s → 0.886s` | `0.56×` 🔴 | `252.8 → 132.4 MiB` | **1.9×** 🟢 | `2.19B → 4.08B` | `0.465s → 0.855s` |
| `good/perf/magma-list-pair-n7.ndjson` | `0.331s → 0.858s` | `0.39×` 🔴 | `178.9 → 52.4 MiB` | **3.4×** 🟢 | `1.58B → 3.28B` | `0.344s → 0.856s` |
| `good/perf/grind-ring-5.ndjson` | `0.631s → 0.683s` | `0.92×` | `31.7 → 29.8 MiB` | `1.1×` | `6.34B → 6.17B` | `1.176s → 1.119s` |
| `good/perf/shared-subterm.ndjson` | `1.095s → 0.628s` | **1.74×** 🟢 | `7.9 → 8.5 MiB` | `0.9×` | `7.65B → 5.02B` | `1.020s → 0.611s` |
| `good/perf/ite-taken-branch.ndjson` | `0.121s → 0.100s` | **1.21×** 🟢 | `18.0 → 18.9 MiB` | `1.0×` | `1.36B → 1.04B` | `0.290s → 0.216s` |
| `good/init-prelude.ndjson` | `0.057s → 0.048s` | **1.18×** 🟢 | `15.6 → 15.3 MiB` | `1.0×` | `0.63B → 0.52B` | `0.159s → 0.119s` |
| `good/perf/app-lam.ndjson` | `0.025s → 0.024s` | **1.07×** 🟢 | `12.8 → 12.9 MiB` | `1.0×` | `0.08B → 0.08B` | `0.039s → 0.032s` |
| `good/perf/prop-struct-projections.ndjson` | `0.019s → 0.015s` | **1.23×** 🟢 | `8.0 → 8.0 MiB` | `1.0×` | `0.25B → 0.21B` | `0.041s → 0.033s` |
| `good/perf/unfold-before-literal.ndjson` | `0.006s → 0.006s` | `0.92×` | `6.4 → 6.9 MiB` | `0.9×` | `0.01B → 0.01B` | `0.006s → 0.006s` |
| `good/perf/unfold-before-literal-fallback.ndjson` | `0.006s → 0.007s` | `0.84×` | `6.5 → 6.9 MiB` | `0.9×` | `0.01B → 0.01B` | `0.006s → 0.007s` |

**Honest Trade-off Assessment**:
- **Memory & Cache Victory (#206 NbE GC + Batch-1)**: Peak RSS collapsed from `7.8 GiB` to `20.7 MiB` on `magma-list-deep-n36` (**386×**), from `3.66 GiB` to `23.1 MiB` on `gf3-matrix-product` (**163×**, simultaneously yielding a **5.26×** speedup), and from `1.0 GiB` to `21.9 MiB` on `grind-field-kernel-cancel` (**46×**, yielding a **1.13×** 4T wall speedup despite `+46.6%` more instructions due to cache residency).
- **Real Latency Regressions**: `magma-list-pair-n21` regressed **4.40×** at 4T (`3.563s → 15.678s`, `+12.11s`, `3.01×` instructions) while retaining `483.8 MiB` peak RSS — a clear signal of repeated NbE GC mark/sweep overhead when the live graph approaches the collection threshold. `magma-list-deep-n36` (+21.5% wall, +65.4% instructions) and several `bad/perf/*` cases (`1.49×–2.11×` slower) show similar GC-frequency vs memory trade-offs. Future work should make the NbE GC trigger adaptive to post-GC live-set survival ratio.

---

## Full Arena 266 Corpus Parity & 10 External Large Inputs

### 266-Case Packaged + Static Parity (`90810e7`, `--strict-arena -j 4`)

Verified via `scripts/check_arena_266_parity.py` with `--release-manifest bench_data/manifests/issue238-3efc637b/release.sha256` against the upstream snapshot `leanprover/lean-kernel-arena@3efc637b` (266 paths, 242 unique SHA-256 digests):

- **Verdict**: **PASS (266/266)** in `21.472 s` (`--threads 4 --jobs 8`):
  - `bad`: `98 / 98` PASS (`0` `UNSOUND_FALSE_ACCEPT`, `0` declined, `0` crashes, `0` timeouts)
  - `good`: `140 / 140` PASS (`0` false rejects, `0` declined, `0` crashes, `0` timeouts)
  - `lean-kernel-arena/tests` (`extra`): `28 / 28` PASS
- **Per-Path Upstream Expectation Audit (`bench_data/manifests/issue238-3efc637b/sources.json` `static_outcomes`)**:
  - **28 / 28 exact match** (`20/20 reject` → exit `1`, `4/4 accept` → exit `0`, `4/4 either` → conservatively rejected with exit `1`: `corner-cases/large-elim-maybe-prop.ndjson`, `corner-cases/let-value-type-mismatch.ndjson`, `corner-cases/positivity-whnf.ndjson`, `corner-cases/proof-param-swap.ndjson`).

### 10 Unmatched External Large Arena Inputs (Frozen Manifest + Windows Pilot Boundary)

The 10 large positive Arena inputs outside the 266-file archive are tracked with pinned upstream SHA-256 digests and export recipes in `bench_data/manifests/issue238-3efc637b/sources.json`:
- **6 prioritized large inputs** (`init`, `std`, `cedar`, `con-leche`, `perf/magma-string-n4`, `perf/magma-string-pair-n9`): Previously measured on a separate Windows 11 desktop (`Intel Core i5-12400`, commit `76c9c48`, recorded in `bench_data/manifests/issue238-3efc637b/windows-large.json` — **not** comparable to 48C Linux timings). In that Windows pilot, `init` (`14.62s`, `614 MiB`), `std` (`21.85s`, `963 MiB`), `perf/magma-string-n4` (`14.84s`, `388 MiB`), and follow-up `con-leche` (`238.61s`, `7588 MiB`) were `accept`; `perf/magma-string-pair-n9` hit its `120s` timeout (`4503 MiB`), and `cedar` hit the local working-set guard (`9240 MiB` at `42.84s`). Those exported NDJSON artifacts are not bundled on this 48C Linux host.
- **4 additional large inputs** (`cslib` 2.50 GB, `mathlib` 6.33 GB, `navier-stokes-euler` 1.56 GB, `reachability` 19.0 MB): Pinned in `sources.json` with SHA-256, sizes, and Lean versions (`4.36.0`, `4.34.0-rc2`, `4.34.1`); not yet exported or timed locally.

---

## Full 10-Checker Arena Leaderboard Comparison (`90810e7`, 4T, 45 Common Cases)

Reference dataset: `bench_data/baselines/arena_leaderboard_ref.json` (`timing_metric: arena_virtual_seconds`, 55 reference paths; 45 matched against the local 238 corpus, 10 unmatched external large inputs listed above).

### A. Mixed Metrics — Local 4T Wall Time vs Arena Virtual Time (`scripts/compare_arena_leaderboard.py --strict`)

> **Timing-basis disclosure**: Local values are 4T sequential wall time (`bench_data/baselines/m5_head_48c_profile238_4t.json`, GNU `time` wrapper included), whereas the Arena reference reports virtual time (`instructions / 6e9` when counters are available, otherwise CPU time). On tiny cases (`< 10 ms`), process startup (~3.6 ms wall) dominates local wall time while virtual time measures sub-millisecond instruction counts. All 45 matched cases = `PASS` (17 Heavy `≥ 50 ms`, 7 Middle `10–50 ms`, 21 Tiny `< 10 ms`).

| Checker | All (45) Wins / Win% | All Geomean / Total | Heavy ≥50ms (17) Wins / Win% | Heavy Geomean / Total | Tiny <10ms (21) Wins / Win% | Tiny Geomean / Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `official` | `44 / 45` (`97.8%`) | **13.13×** / **4.18×** | `16 / 17` (`94.1%`) | **4.88×** / **3.17×** | `21 / 21` (`100.0%`) | **25.56×** / **403.50×** |
| `con-ron` | `43 / 45` (`95.6%`) | **9.36×** / **2.91×** | `15 / 17` (`88.2%`) | **3.15×** / **2.14×** | `21 / 21` (`100.0%`) | **19.93×** / **297.19×** |
| `nanoda` | `32 / 45` (`71.1%`) | **4.19×** / **3.49×** | `15 / 17` (`88.2%`) | **3.20×** / **2.58×** | `10 / 21` (`47.6%`) | **3.46×** / **371.16×** |
| `alien` | `34 / 45` (`75.6%`) | **3.07×** / **3.05×** | `6 / 17` (`35.3%`) | `0.89×` / **2.16×** | `21 / 21` (`100.0%`) | **10.04×** / **415.54×** |
| `pestka` | `19 / 45` (`42.2%`) | **1.08×** / **1.02×** | `9 / 17` (`52.9%`) | `0.76×` / `0.74×` | `4 / 21` (`19.0%`) | **1.13×** / **126.42×** |
| `mathgraph` | `9 / 45` (`20.0%`) | `0.71×` / `0.58×` | `4 / 17` (`23.5%`) | `0.68×` / `0.48×` | `3 / 21` (`14.3%`) | `0.72×` / **44.10×** |
| `gruszka` | `5 / 45` (`11.1%`) | `0.53×` / `0.31×` | `2 / 17` (`11.8%`) | `0.28×` / `0.23×` | `1 / 21` (`4.8%`) | `0.75×` / **32.22×** |
| `kefir` | `12 / 45` (`26.7%`) | `0.47×` / `0.27×` | `6 / 17` (`35.3%`) | `0.39×` / `0.27×` | `1 / 21` (`4.8%`) | `0.40×` / `0.52×` |
| `rpylean` | `7 / 45` (`15.6%`) | `0.37×` / `0.72×` | `3 / 17` (`17.6%`) | `0.24×` / `0.60×` | `3 / 21` (`14.3%`) | `0.47×` / **55.49×** |
| `nano-lean` | `4 / 45` (`8.9%`) | `0.33×` / `0.32×` | `2 / 17` (`11.8%`) | `0.23×` / `0.22×` | `2 / 21` (`9.5%`) | `0.42×` / **46.31×** |

### B. Same-Metric Arena Virtual Time — Local 4T `instructions:u / 6e9` vs Arena Virtual Time

> **Timing-basis disclosure**: Both sides use Arena's virtual-second formula (`instructions:u / 6e9` on 4T `--strict-arena`, 100% hardware counter coverage, 0 measurement errors; cohort partition kept identical to Table A for side-by-side comparability). Note that `instructions:u` sums retired user instructions across all 4 worker threads (e.g., `grind-field-kernel-cancel` is `2.71 s` wall across 4 threads = `10.97 s` virtual).

| Checker | All (45) Wins / Win% | All Geomean / Total | Heavy ≥50ms (17) Wins / Win% | Heavy Geomean / Total | Tiny <10ms (21) Wins / Win% | Tiny Geomean / Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `official` | `44 / 45` (`97.8%`) | **27.19×** / **3.98×** | `16 / 17` (`94.1%`) | **4.02×** / **3.02×** | `21 / 21` (`100.0%`) | **137.91×** / **1429.50×** |
| `con-ron` | `43 / 45` (`95.6%`) | **19.39×** / **2.77×** | `15 / 17` (`88.2%`) | **2.59×** / **2.03×** | `21 / 21` (`100.0%`) | **107.50×** / **1052.88×** |
| `nanoda` | `43 / 45` (`95.6%`) | **8.67×** / **3.32×** | `15 / 17` (`88.2%`) | **2.64×** / **2.45×** | `21 / 21` (`100.0%`) | **18.66×** / **1314.94×** |
| `alien` | `33 / 45` (`73.3%`) | **6.36×** / **2.91×** | `7 / 17` (`41.2%`) | `0.73×` / **2.06×** | `21 / 21` (`100.0%`) | **54.16×** / **1472.16×** |
| `pestka` | `29 / 45` (`64.4%`) | **2.23×** / `0.97×` | `4 / 17` (`23.5%`) | `0.62×` / `0.71×` | `21 / 21` (`100.0%`) | **6.09×** / **447.88×** |
| `mathgraph` | `25 / 45` (`55.6%`) | **1.47×** / `0.55×` | `4 / 17` (`23.5%`) | `0.56×` / `0.46×` | `19 / 21` (`90.5%`) | **3.89×** / **156.24×** |
| `gruszka` | `24 / 45` (`53.3%`) | **1.09×** / `0.29×` | `3 / 17` (`17.6%`) | `0.23×` / `0.22×` | `19 / 21` (`90.5%`) | **4.06×** / **114.16×** |
| `kefir` | `27 / 45` (`60.0%`) | `0.96×` / `0.26×` | `3 / 17` (`17.6%`) | `0.32×` / `0.25×` | `20 / 21` (`95.2%`) | **2.14×** / **1.83×** |
| `rpylean` | `18 / 45` (`40.0%`) | `0.77×` / `0.69×` | `3 / 17` (`17.6%`) | `0.20×` / `0.57×` | `12 / 21` (`57.1%`) | **2.53×** / **196.57×** |
| `nano-lean` | `14 / 45` (`31.1%`) | `0.67×` / `0.30×` | `2 / 17` (`11.8%`) | `0.19×` / `0.20×` | `12 / 21` (`57.1%`) | **2.26×** / **164.08×** |

- **Key Takeaways**:
  - Under same-metric virtual seconds, `fast-lean-kernel` beats **all 10 checkers on Tiny** (`2.14×–137.91×` geomean), beats **7 of 10 checkers on All geomean**, and beats `official` on **44 / 45 cases** (sole loss: `good/perf/shared-subterm.ndjson`, `0.837 s` virtual vs `0.062 s`).
  - On the **17 Heavy cases**, `fast-lean-kernel` beats `official`, `nanoda`, and `con-ron` decisively (and beats `nano-lean`/`gruszka`/`kefir` on `gf3-matrix-product`: `0.718 s` virtual), while trailing `pestka`..`nano-lean` in total/geomean due primarily to four heavy cases: `magma-list-deep-n36` (`20.27 s`), `grind-field-kernel-cancel` (`10.97 s`), `magma-list-pair-n21` (`7.34 s`), and `shared-subterm` (`0.84 s`).

---

## Refreshed Lean 4.36.0 `.olean` + `.olean.private` Lazy Proof-Reclamation RSS Parity (`90810e7`)

Canonical baseline: `bench_data/baselines/m5_cp08_olean_lazy_rss.json` (`48c-xeon-5118-linux-x86_64`, `--threads 4`, `--wave-budget-mib 24`, full proof verification `ACCEPTED`, `unsound = []`).

| Closure | Modules / Decls | Waves | Theorems Verified & Stripped | `safe_checked` (Eager → Lazy) | Eager Peak RSS | Lazy Peak RSS | RSS Drop | Exprs Reclaimed | Eager Wall → Lazy Wall |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `Init` | `668 / 66,150` | `16` | `45,588` | `66,020 → 66,091` (**+71**) ✅ | `373.4 MiB` | `197.4 MiB` | **-47.1%** | `81.5%` | `17.87s → 22.21s` (`+24.3%`) |
| `Std` | `994 / 111,901` | `27` | `76,428` | `111,689 → 111,787` (**+98**) ✅ | `533.4 MiB` | `282.1 MiB` | **-47.1%** | `77.1%` | `26.64s → 35.57s` (`+33.5%`) |
| `Lean` | `2,419 / 212,552` | `70` | `89,752` | `211,469 → 211,584` (**+115**) ✅ | `1056.4 MiB` | `418.4 MiB` | **-60.4%** | `64.3%` | `34.75s → 50.71s` (`+45.9%`) |

- **Why `safe_checked_lazy >= safe_checked_eager` (Zero Deficit)**: Prior CP08 baselines reported a `-8 / -4 / -8` `safe_checked` deficit between lazy and eager modes. After commit `218ae6f` calibrated wave counting and cross-wave handling, multi-wave lazy streaming conservatively re-verifies cross-wave re-exported theorems whose proof body from an earlier wave was already stripped, guaranteeing `safe_checked_lazy >= safe_checked_eager` (`+71 / +98 / +115` conservative re-checks; zero skipped proofs).
- **Honest Wall-Time Trade-off**: Streaming across 16–70 waves adds `+24.3%` to `+45.9%` wall time (`load_s` + `dag_s` per-wave overhead plus cross-wave re-checks) in exchange for `47.1%` to `60.4%` Peak RSS reduction.

---

## Tightened 48C Performance Budget (`bench_data/budgets/m4_48c_default.json`)

Regenerated from `bench_data/baselines/m5_head_48c_profile238_4t.json` via `scripts/extract_perf_budget.py` (`--headroom 1.25 --default-cap-ms 500`) and verified PASS (`0` violations) by `scripts/check_perf_budget.py`:

| Budget Cap | Previous M4 Budget | Tightened M5 Budget (`1.25×` headroom) | Change |
| :--- | ---: | ---: | :--- |
| `max_total_wall_s` | `79.222 s` | **`67.388 s`** | `-14.9%` tighter |
| `max_p90_ms` | `1649.740 ms` | **`18.952 ms`** | **87.0× tighter** |
| `max_p99_ms` | `59432.271 ms` | **`4425.443 ms`** | **13.4× tighter** |
| `max_case_ms` (default cap) | `500.0 ms` | **`500.0 ms`** | Unchanged |
| `per_case_max_ms` overrides (`> 500 ms`) | `28` cases | **`13` cases** | 15 former slow cases now under `500 ms` default cap |
| `good/perf/magma-list-deep-n36.ndjson` | `78503.032 ms` | **`24076.162 ms`** | **3.26× tighter** |
| `good/perf/gf3-matrix-product.ndjson` | `22278.060 ms` | **`1177.438 ms`** | **18.9× tighter** |
| `good/perf/grind-field-kernel-cancel.ndjson` | `43083.182 ms` | **`3385.505 ms`** | **12.7× tighter** |
| `good/perf/magma-list-pair-n21.ndjson` | `11808.904 ms` | `19596.955 ms` | Widened `+66%` to reflect measured 4T regression (`15.678 s`) pending NbE GC tuning |
