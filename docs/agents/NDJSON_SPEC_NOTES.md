# `lean4export` NDJSON v3.1.0 精确规格考古笔记 (`NDJSON_SPEC_NOTES.md`)

> **项目与版本说明**：本项目现名 **`Sieve`**（原 `fast-lean-kernel`）；本文档基于 v1 考古整理，仅供参考，如有差异以 v2 源码与 `docs/ARCHITECTURE_AND_METHODS.md` 为准。  
> **考古作者**：Track D / Role-4（红队审计 & 规格考古工程师）  
> **适用对象**：Track B / Role-1（手写零拷贝解析器 `src/parse/ndjson.rs` + Tier-1 Arena）、0 号总控（`src/types.rs` 契约复核）、2/3 号内核开发  
> **数据来源**：全量机扫 `/root/fast-lean-kernel-assets/` 下全部 **266 个** 真实 `.ndjson` 文件（`good/` 140 个 / 38.67 MiB、`bad/` 98 个 / 14.86 MiB、`lean-kernel-arena/` 28 个 / 0.49 MiB），共计 **1,093,179 行**，并交叉核对 `lean-kernel-arena/test-printer/TestPrinter/NdjsonParser.lean` 及各测试 YAML 规范。  
> **铁律**：以下每一条字段名、类型、值域、键顺序与样例均来自真实文件实测，**零凭记忆猜测**。

---

## 一、文件物理格式与词法边界（实测）

| 维度 | 266 文件全量实测结果 | 1 号解析器实现要求 |
| :--- | :--- | :--- |
| **编码与 BOM** | 全部合法 UTF-8，0 个 BOM；**150 / 266 文件含原始非 ASCII UTF-8 字节**（标识符如 `α`, `β`, `σ` 及 `strVal` 中的 `"é€😀"`） | 必须按合法 UTF-8 处理，严禁假设纯 ASCII |
| **行分隔符** | 全部使用 LF (`\n`)，0 个 CRLF (`\r\n`)，266 / 266 文件均有末尾 `\n`，0 个空行，0 个行首/行尾空白 | 以 `memchr(b'\n', ...)` 切行；顺带兼容尾 `\r` 和末尾无 `\n` / 空行 |
| **对象内空白** | 大多数为紧凑 JSON（`{"ie":0,"sort":1}`），但 **3,351 行带 `": "`、3,342 行带 `", "` 空格**（见 `good/bugs/nat-log2-not-native.ndjson` 等） | **必须跳过标准 JSON 空白**（`0x20`, `0x09`, `0x0D`, `0x0A`），绝不可写死无空格偏移 |
| **单行长度** | 实测最长 **2,372 字节**（`good/init-prelude.ndjson:15688` 的 13 构造子 `inductive` 行） | Mathlib 单行可能更大，**严禁固定小缓冲区截断**，直接基于 `mmap` 切片扫描 |
| **字符串转义** | 实测出现 `\n`（2 次，`good/init-prelude.ndjson:51868`）及 `\u03b1` / `\u03b2`（4 次，`bad/bugs/nested-name-capture.ndjson:53-54`） | **必须完整支持 RFC 8259 转义**：`\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`, `\uXXXX`（含 UTF-16 代理对 `\uD800..\uDBFF` + `\uDC00..\uDFFF` 解码为单 UTF-8 码点）；无 `\` 时走零拷贝切片快路径 |
| **重复 JSON 键 / 语法错误** | 0 个解析错误 | 非法 JSON 语法直接返回 `ParseError`（注意区分解析错误与内核拒绝） |

---

## 二、文件头 `meta` 记录规格

* **位置与数量**：全部 266 个文件**均在第 1 行**且**仅出现 1 次** `{"meta": ...}`。
* **精确结构**：
  ```json
  {
    "meta": {
      "exporter": { "name": "<string>", "version": "<string>" },
      "format":   { "version": "<string>" },
      "lean":     { "githash": "<string>", "version": "<string>" }
    }
  }
  ```
* **全量实测取值**：
  * `meta.format.version`：266 / 266 均为 **`"3.1.0"`**（若遇非 `"3.1.0"` 应明确报错或 `Declined`）。
  * `meta.exporter.name`：`"lean4export"`（262 个）、`"handcrafted"`（4 个）。
  * `meta.exporter.version`：`"3.1.0"`（262 个）、`"0.1.0"`（4 个）。
  * `meta.lean.version`：`"4.36.0"`（220）、`"4.29.1"`（29）、`"4.35.0"`（9）、`"4.34.1"`（8）。
  * `meta.lean.githash`：40 位 hex、全零串 `"0000...0000"`，或字面量 `"generated"`（不可强校验 hex）。
* **真实原文样例**：
  * `good/bugs/nat-log2-not-native.ndjson:1`
    ```json
    {"meta": {"exporter": {"name": "lean4export", "version": "3.1.0"}, "format": {"version": "3.1.0"}, "lean": {"githash": "eb6cafb7290e8bd5f2937522d8d804f58f02bafc", "version": "4.35.0"}}}
    ```
  * `good/other/level-index-out-of-order.ndjson:1`
    ```json
    {"meta":{"exporter":{"name":"handcrafted","version":"0.1.0"},"format":{"version":"3.1.0"},"lean":{"githash":"2fcce7258eeb6e324366bc25f9058293b04b7547","version":"4.29.1"}}}
    ```

---

## 三、顶层记录全景与「键顺序不固定」铁律

全量 1,093,179 行共出现 **23 种顶层逻辑记录**（不含 `mdata`），以及 **27 种精确顶层键顺序**。

### 3.1 顶层记录频次与键顺序变异实测表

| 类别 | 顶层键集合（无序） | 总出现次数 | 实测出现过的精确键顺序（括号内为频次） |
| :--- | :--- | ---: | :--- |
| 文件头 | `{"meta"}` | 266 | `("meta",)` (266) |
| Name | `{"in", "str"}` | 80,413 | `("in", "str")` (80,413) |
| Name | `{"in", "num"}` | 40,711 | `("in", "num")` (40,711) |
| Level | `{"il", "succ"}` | 625 | `("il", "succ")` (625) |
| Level | `{"il", "param"}` | 623 | `("il", "param")` (623) |
| Level | `{"il", "max"}` | 365 | `("il", "max")` (365) |
| Level | `{"il", "imax"}` | 98 | `("il", "imax")` (98) |
| Expr | `{"ie", "app"}` | 678,155 | **`("app", "ie")` (677,989) 与 `("ie", "app")` (166)** ⚠️ |
| Expr | `{"ie", "lam"}` | 130,757 | `("ie", "lam")` (130,757) |
| Expr | `{"ie", "forallE"}` | 94,054 | **`("forallE", "ie")` (93,916) 与 `("ie", "forallE")` (138)** ⚠️ |
| Expr | `{"ie", "const"}` | 27,395 | **`("const", "ie")` (27,299) 与 `("ie", "const")` (96)** ⚠️ |
| Expr | `{"ie", "bvar"}` | 11,285 | **`("bvar", "ie")` (11,237) 与 `("ie", "bvar")` (48)** ⚠️ |
| Expr | `{"ie", "letE"}` | 5,174 | `("ie", "letE")` (5,174) |
| Expr | `{"ie", "proj"}` | 1,643 | `("ie", "proj")` (1,643) |
| Expr | `{"ie", "sort"}` | 1,426 | `("ie", "sort")` (1,426) |
| Expr | `{"ie", "natVal"}` | 1,113 | `("ie", "natVal")` (1,113) |
| Expr | `{"ie", "strVal"}` | 264 | `("ie", "strVal")` (264) |
| Expr | `{"ie", "mdata"}` | 0 | 规范保留（详见 §5.3.11），须支持任意键顺序 |
| Decl | `{"def"}` | 9,896 | `("def",)` (9,896) |
| Decl | `{"thm"}` | 7,002 | `("thm",)` (7,002) |
| Decl | `{"inductive"}` | 1,771 | `("inductive",)` (1,771) |
| Decl | `{"quot"}` | 66 | `("quot",)` (66) |
| Decl | `{"axiom"}` | 47 | `("axiom",)` (47) |
| Decl | `{"opaque"}` | 30 | `("opaque",)` (30) |

### 3.2 嵌套对象键顺序不固定实证（极其关键！）

以下嵌套对象在真实文件中**均实测存在多种键顺序**：
* `ie.app`：`("arg", "fn")` (677,989) **vs** `("fn", "arg")` (166)
* `ie.forallE`：**3 种顺序**——`("binderInfo", "body", "name", "type")` (94,014)、`("name", "type", "body", "binderInfo")` (30)、`("binderInfo", "name", "type", "body")` (10)
* `ie.lam`：**3 种顺序**——`("binderInfo", "body", "name", "type")` (130,723)、`("name", "type", "body", "binderInfo")` (22)、`("binderInfo", "name", "type", "body")` (12)
* `def`：`("all", "hints", "levelParams", "name", "safety", "type", "value")` (9,894) **vs** `("name", "levelParams", "type", "value", "hints", "safety", "all")` (2)
* `thm`：`("all", "levelParams", "name", "type", "value")` (7,000) **vs** `("name", "levelParams", "type", "value", "all")` (2)
* `inductive`：`("ctors", "recs", "types")` (1,743) **vs** `("types", "ctors", "recs")` (28)
* `inductive.types[]` / `ctors[]` / `recs[]`：均出现 **字母序** 与 **Lean 结构体字段定义序** 两种顺序！

> **【给 1 号解析器的硬性铁律】**
> 1. **任何层级（顶层 + 所有嵌套对象）均禁止假设键顺序！** 一律写 `loop { parse_key -> match key_bytes { ... } }` 循环消费键值，并用位掩码 `seen_mask: u16` 校验必填字段齐全且无重复。
> 2. 顶层二键对象（`in`/`il`/`ie` 行）的 ID 键可能排在第 1 位也可能排在第 2 位：必须先读完本行两个字段再插入映射表（对于占比 62% 的 `app` 热路径，可在循环内零分配落入栈上局部变量 `let mut id = None; let mut payload = None;`）。

---

## 四、内部化表 ID 规则、流式交错与稀疏/乱序陷阱

### 4.1 三张表的 0 号哨兵差异（**高危易错点！**）

| 表名 | JSON 键 | ID `0` 语义 | 实测 `min_id` | 实测 `max_id` | 特别注意 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Name** | `"in"` | **隐式预置 `Name::Anonymous`**（从未显式定义） | `1` | `16,546` | 初始化即预装 `0 -> NameId::ANONYMOUS` |
| **Level** | `"il"` | **隐式预置 `Level::Zero`**（从未显式定义） | `1` | `113` | 初始化即预装 `0 -> LevelId::ZERO` |
| **Expr** | `"ie"` | **⚠️ 非预置！正常显式定义！**（264/266 文件定义了 `"ie": 0`） | **`0`** | `184,122` | **绝不可**把 `ie=0` 当空占位或从 1 开始编号！ |

### 4.2 稀疏跳跃与乱序实测证据（`good/` 必过！）

1. **`good/other/sparse-name-index.ndjson` 全文（必须 `Accepted`）**：
   ```json
   {"meta":{"exporter":{"name":"handcrafted","version":"0.1.0"},"format":{"version":"3.1.0"},"lean":{"githash":"2fcce7258eeb6e324366bc25f9058293b04b7547","version":"4.29.1"}}}
   {"in":2,"str":{"pre":0,"str":"foo"}}
   {"ie":4,"sort":0}
   {"axiom":{"isUnsafe":false,"levelParams":[],"name":2,"type":4}}
   ```
   * `in` 跳过 `1` 直接定义 `2`；`ie` 跳过 `0..3` 直接定义 `4`。
2. **`good/other/level-index-out-of-order.ndjson` 全文（必须 `Accepted`）**：
   ```json
   {"meta":{"exporter":{"name":"handcrafted","version":"0.1.0"},"format":{"version":"3.1.0"},"lean":{"githash":"2fcce7258eeb6e324366bc25f9058293b04b7547","version":"4.29.1"}}}
   {"in":1,"str":{"pre":0,"str":"foo"}}
   {"il":2,"succ":0}
   {"il":1,"succ":2}
   {"ie":0,"sort":1}
   {"axiom":{"isUnsafe":false,"levelParams":[],"name":1,"type":0}}
   ```
   * 先定义 `il: 2 = succ(0)`，再定义 `il: 1 = succ(2)`（乱序，但**仍然满足拓扑先定义后引用**）。

3. **全量引用与交错审计结论**：
   * **前向引用**：全部 266 个文件（含 98 `bad/`）中 **0 处前向引用**、**0 处未定义 ID 引用**、**0 处重复定义同一 raw ID**。
   * **流式交错**：**224 / 266 个文件**中，声明记录（`def`/`thm`/`inductive` 等）与 `in`/`il`/`ie` 定义**全程交错出现**（导出器按需输出新节点再输出声明）。解析器**必须是单遍流式处理**，严禁假设“先全读完内部化表再读声明”。
   * **给 1 号的映射表推荐结构（Hybrid Dense + Overflow）**：
     * 维护 `dense: Vec<u32>`（哨兵 `u32::MAX` 表示未定义，上限如 `raw_id < 16_777_216` 且满足 `raw_id < (count + 4096) * 8` 时按需 `resize` 填充 `u32::MAX`），超出稠密阈值的超大稀疏 ID 自动落入 `overflow: FxHashMap<u64, u32>`。
     * 效果：Mathlib 全程 $O(1)$ 无哈希直查，同时天然免疫红队 `{"in": 9999999999, ...}` 稀疏 OOM 攻击！
     * 如遇重复定义同一 raw ID 或引用未定义 raw ID，返回明确错误（不可越界 panic）。

---

## 五、逐记录精确 Schema 与真实原文样例

以下所有类型标注均对应 JSON 物理类型：`uint` = 非负 JSON 整数、`str` = JSON 字符串、`bool` = `true`/`false`、`NameIdx`/`LevelIdx`/`ExprIdx` = 指向对应表的 `uint`。

### 5.1 Name 记录（`"in"`）

仅 2 种变体，每条记录必含 `"in": uint` 与以下二者之一：

1. **`str`（字符串段名）**：`{"in": NameIdx, "str": {"pre": NameIdx, "str": str}}`
   * `pre` 可为 `0`（根名称，挂在 `Anonymous` 下）。
   * 实测最长段名 47 字节，含 UTF-8 与 `\uXXXX` 转义（如 `"\u03b1"` → `"α"`）。
   * 真实样例（`good/bugs/nat-log2-not-native.ndjson:2`）：
     ```json
     {"in": 1, "str": {"pre": 0, "str": "Eq"}}
     ```
2. **`num`（数值段名）**：`{"in": NameIdx, "num": {"pre": NameIdx, "i": uint}}`
   * 实测 `i` 均为 JSON 整数（40,711 / 40,711），值域 **`[0, 4_283_319_217]`**（来自卫生宏哈希，已逼近 `u32::MAX = 4,294,967,295`！）。
   * 解析为 **`u64`** 对应 `NameNode::Num { parent, n: u64 }`（注意理论边界：Lean 4 `Name.num` 为 `Nat`，若将来红队构造超 `u64` 整数，解析器应显式报错而非静默截断）。
   * 真实样例（`good/bugs/nat-log2-not-native.ndjson:11`）：
     ```json
     {"in": 8, "num": {"i": 0, "pre": 7}}
     ```

### 5.2 Universe Level 记录（`"il"`）

仅 4 种变体（`zero` 由隐式 `il=0` 承担，无 `"zero"` 记录），每条必含 `"il": LevelIdx` 与以下四者之一：

| 变体键 | 值 JSON 类型 | 精确语义 | 真实原文样例 |
| :--- | :--- | :--- | :--- |
| `"succ"` | `LevelIdx`（裸整数） | `Level::Succ(u)` | `{"il": 3, "succ": 0}` (`good/bugs/nat-log2-not-native.ndjson:62`) |
| `"max"` | `[LevelIdx, LevelIdx]`（长度恒 2） | `Level::Max(u, v)` | `{"il": 7, "max": [3, 2]}` (`good/bugs/nat-log2-not-native.ndjson:423`) |
| `"imax"` | `[LevelIdx, LevelIdx]`（长度恒 2） | `Level::IMax(u, v)` | `{"il": 6, "imax": [2, 5]}` (`good/bugs/nat-log2-not-native.ndjson:299`) |
| `"param"` | `NameIdx`（裸整数） | `Level::Param(name)` | `{"il": 1, "param": 2}` (`good/bugs/nat-log2-not-native.ndjson:4`) |

### 5.3 Expr 记录（`"ie"`）

全部 11 种变体（10 种实测高频出现 + 1 种规范保留 `mdata`），每条必含 `"ie": ExprIdx` 与以下之一（**注意键顺序可互换**）：

#### 5.3.1 `bvar`（De Bruijn 索引）
* 格式：`{"bvar": uint, "ie": ExprIdx}` 或 `{"ie": ExprIdx, "bvar": uint}`
* 实测范围：`[0, 3999]`（0 例超 `u16`）。解析为 `u32`；注意 `loose_bvar_range = idx.saturating_add(1).min(u16::MAX as u32) as u16`。
* 真实样例（`bad/bugs/closure-level-subst.ndjson:22` & `good/bugs/nat-log2-not-native.ndjson:12`）：
  ```json
  {"ie":1,"bvar":0}
  {"bvar": 0, "ie": 1}
  ```

#### 5.3.2 `sort`（宇宙 Sort）
* 格式：`{"ie": ExprIdx, "sort": LevelIdx}`
* 真实样例（`good/bugs/nat-log2-not-native.ndjson:6`）：
  ```json
  {"ie": 0, "sort": 1}
  ```

#### 5.3.3 `const`（常量应用）
* 格式：`{"const": {"name": NameIdx, "us": [LevelIdx, ...]}, "ie": ExprIdx}`
* 实测 `us` 数组长度 `[0, 7]`（可为空 `[]`），元素可为 `0`。
* 真实样例（`good/bugs/nat-log2-not-native.ndjson:19` & `:785`）：
  ```json
  {"const": {"name": 1, "us": [1]}, "ie": 7}
  {"ie": 588, "const": {"name": 9, "us": [3]}}
  ```

#### 5.3.4 `app`（函数应用，占总行数 62%！）
* 格式：`{"app": {"fn": ExprIdx, "arg": ExprIdx}, "ie": ExprIdx}`（注意键序可为 `arg, fn` 或 `fn, arg`！）
* 真实样例（`good/bugs/nat-log2-not-native.ndjson:20` & `:782`）：
  ```json
  {"app": {"arg": 2, "fn": 7}, "ie": 8}
  {"ie": 585, "app": {"fn": 509, "arg": 516}}
  ```

#### 5.3.5 `lam` 与 5.3.6 `forallE`（Lambda 与依赖积 Pi）
* 格式：
  ```json
  {"ie": ExprIdx, "lam":     {"name": NameIdx, "type": ExprIdx, "body": ExprIdx, "binderInfo": "<BinderInfo>"}}
  {"forallE": {"name": NameIdx, "type": ExprIdx, "body": ExprIdx, "binderInfo": "<BinderInfo>"}, "ie": ExprIdx}
  ```
* `name` 允许为 `0`（`Anonymous`，实测 `min = 0`）。
* `binderInfo` 精确 4 枚举字符串（全量实测无其他值）：
  * `"default"` → `BinderInfo::Default`
  * `"implicit"` → `BinderInfo::Implicit`
  * `"strictImplicit"` → `BinderInfo::StrictImplicit`
  * `"instImplicit"` → `BinderInfo::InstImplicit`
* **Hash-Consing 铁律**：`lam` / `forallE` 的全局 Hash-Consing key **仅由 `(tag, domain_ty, body)` 决定，严禁混入 `name` 与 `binderInfo`**！
* 真实样例（`good/bugs/nat-log2-not-native.ndjson:56`、`bad/bugs/large-elim-param.ndjson:37`）：
  ```json
  {"ie": 38, "lam": {"binderInfo": "default", "body": 1, "name": 14, "type": 24}}
  {"ie": 11, "forallE": {"name": 0, "type": 7, "body": 1, "binderInfo": "default"}}
  ```

#### 5.3.7 `letE`（局部定义）
* 格式：
  ```json
  {"ie": ExprIdx, "letE": {"name": NameIdx, "type": ExprIdx, "value": ExprIdx, "body": ExprIdx, "nondep": bool}}
  ```
* ⚠️ **高危大小写坑**：布尔字段名是**全小写 `"nondep"`**（5,174 / 5,174），**不是** `"nonDep"`！
* 实测 `nondep` 全为 `false`（Lean 4.35+ 仍有 `true` 可能，必须正常解析存入 `expr_flags::NON_DEP_LET`）。
* 真实样例（`good/bugs/nat-log2-not-native.ndjson:773`）：
  ```json
  {"ie": 577, "letE": {"body": 1, "name": 160, "nondep": false, "type": 575, "value": 576}}
  ```

#### 5.3.8 `proj`（原始结构体投影）
* 格式：
  ```json
  {"ie": ExprIdx, "proj": {"typeName": NameIdx, "idx": uint, "struct": ExprIdx}}
  ```
* ⚠️ **字段名确认**：结构名是 **`"typeName"`**、字段下标是 **`"idx"`**（实测 `[0, 199]`）、结构体表达式是 **`"struct"`**。
* 真实样例（`good/bugs/nat-log2-not-native.ndjson:158`）：
  ```json
  {"ie": 107, "proj": {"idx": 0, "struct": 1, "typeName": 26}}
  ```

#### 5.3.9 `natVal`（自然数字面量）
* 格式：`{"ie": ExprIdx, "natVal": "<decimal-digits-string>"}`
* ⚠️ **高危大整数坑**：
  * JSON 值是**十进制字符串**（1,113 / 1,113 均为 `str`，**非 JSON 数字**）！
  * 实测已出现 **超过 `u64::MAX` 的 20 位大整数 `18446744073709551616` ($= 2^{64}$)**，见 `good/bugs/nat-shift-huge.ndjson:5700` 与 `good/init-prelude.ndjson:33064`！
  * 1 号解析器必须先尝试解析为 `u64` 内联（`ExprHot::LitNat { a = lo, b = hi, c = 0 }`），溢出 `u64::MAX` 时存入冷表 `BigUint` 并置 `c = cold_idx + 1`。
  * 需校验字符串非空且全为 ASCII 数字 `'0'..='9'`（防止 `"-1"` 或 `"abc"` 混入）。
* 真实样例（`good/bugs/nat-shift-huge.ndjson:5700`）：
  ```json
  {"ie":4545,"natVal":"18446744073709551616"}
  ```

#### 5.3.10 `strVal`（字符串字面量）
* 格式：`{"ie": ExprIdx, "strVal": "<string>"}`
* ⚠️ **避坑实证**：值直接是 **JSON 字符串**（264 / 264 均为 `str`）。注：`lean-kernel-arena/test-printer/TestPrinter/NdjsonParser.lean:219` 中将其误写为对象，**以真实 NDJSON 为准**！
* 实测含空串 `""`（10 次）、`\n` 转义（2 次）、多字节 UTF-8 + 4 字节 emoji `"é€😀"`（`good/bugs/str-lit-utf8.ndjson:10718`）。
* 真实样例：
  ```json
  {"ie":8534,"strVal":"é€😀"}
  {"ie":44285,"strVal":"maximum recursion depth has been reached\nuse `set_option maxRecDepth <num>` to increase limit\nuse `set_option diagnostics true` to get diagnostic information"}
  ```

#### 5.3.11 `mdata`（元数据包装，规范保留）
* 实测频次：266 文件中出现 **0 次**（当前 `lean4export` 3.1.0 导出前已剥离或极少产出）。
* 规范形态（据 `TestPrinter/NdjsonParser.lean:224-230`）：
  ```json
  {"ie": ExprIdx, "mdata": {"data": { ... }, "expr": ExprIdx}}
  ```
* 实现建议：1 号解析器**必须实现通用 `skip_json_value()`** 来跳过任意嵌套结构的 `"data"` 对象，并将 `"expr"` 指向的内层表达式记为 `ExprTag::MData { a: inner }`（或在 Arena 层直接透明指向 `inner`——注意对内核而言 `MData` 完全透明）。

---

### 5.4 6 种顶层声明记录精确 Schema

#### 5.4.1 `axiom`（47 次）
* 字段：`name: NameIdx`, `levelParams: [NameIdx]`, `type: ExprIdx`, `isUnsafe: bool`
* 真实样例（`good/init-prelude.ndjson:35885`）：
  ```json
  {"axiom":{"isUnsafe":false,"levelParams":[5],"name":4613,"type":30250}}
  ```

#### 5.4.2 `def`（9,896 次）
* 字段：`name: NameIdx`, `levelParams: [NameIdx]`, `type: ExprIdx`, `value: ExprIdx`, `hints: Hints`, `safety: Safety`, `all: [NameIdx]`
* **`hints` 是多态 JSON 类型**（必须根据首字节 `"` vs `{` 分支）：
  * `"abbrev"` (6,077 次) → `ReducibilityHints::Abbrev`
  * `"opaque"` (133 次) → `ReducibilityHints::Opaque`
  * `{"regular": uint}` (3,686 次，实测值域 `[0, 1023]`) → `ReducibilityHints::Regular(h)`
* **`safety` 精确 3 枚举**：`"safe"` (9,894)、`"unsafe"` (1)、`"partial"` (1)。
* 真实样例：
  * `regular`（`good/bugs/nat-log2-not-native.ndjson:105`）：
    ```json
    {"def": {"all": [24], "hints": {"regular": 1}, "levelParams": [], "name": 24, "safety": "safe", "type": 44, "value": 73}}
    ```
  * `abbrev`（`good/bugs/nat-log2-not-native.ndjson:162`）：
    ```json
    {"def": {"all": [39], "hints": "abbrev", "levelParams": [11], "name": 39, "safety": "safe", "type": 106, "value": 110}}
    ```
  * `opaque`（`good/perf/grind-ring-5.ndjson:11355`）：
    ```json
    {"def":{"all":[1768],"hints":"opaque","levelParams":[],"name":1768,"safety":"safe","type":7939,"value":9065}}
    ```
  * `unsafe` / `partial`（`bad/tutorial/140_falseFromUnsafe.ndjson:20` & `141_falseFromPartial.ndjson:20`）：
    ```json
    {"def":{"all":[6],"hints":"opaque","levelParams":[],"name":6,"safety":"unsafe","type":1,"value":9}}
    {"def":{"all":[6],"hints":"opaque","levelParams":[],"name":6,"safety":"partial","type":1,"value":9}}
    ```

#### 5.4.3 `thm`（7,002 次）
* 字段：`name: NameIdx`, `levelParams: [NameIdx]`, `type: ExprIdx`, `value: ExprIdx`, `all: [NameIdx]`
* 真实样例（`good/bugs/nat-log2-not-native.ndjson:238`）：
  ```json
  {"thm": {"all": [44], "levelParams": [11], "name": 44, "type": 140, "value": 163}}
  ```

#### 5.4.4 `opaque`（30 次）
* 字段：`name: NameIdx`, `levelParams: [NameIdx]`, `type: ExprIdx`, `value: ExprIdx`, `isUnsafe: bool`（建议兼容省略默认 `false`，见 `NdjsonParser.lean:300`）, `all: [NameIdx]`（注意：实测 `all` 长度可为 `2`，见 `good/init-prelude.ndjson:29585` `Lean.Syntax.getHeadInfo?`！）
* 真实样例（`good/init-prelude.ndjson:11745`）：
  ```json
  {"opaque":{"all":[1919],"isUnsafe":false,"levelParams":[],"name":1919,"type":9471,"value":9475}}
  ```

#### 5.4.5 `quot`（66 次）
* ⚠️ **独立逐条导出**：4 个商类型常量（`Quot`, `Quot.mk`, `Quot.lift`, `Quot.ind`）以 **4 条独立的 `{"quot": ...}` 行** 依次出现，中间会穿插 `in`/`il`/`ie` 行！
* 字段：`name: NameIdx`, `levelParams: [NameIdx]`（长度 1..2）, `type: ExprIdx`, `kind: "type" | "ctor" | "lift" | "ind"`
* 真实样例（`good/init-prelude.ndjson:21966, 21974, 21990, 22008`）：
  ```json
  {"quot":{"kind":"type","levelParams":[5],"name":3059,"type":18273}}
  {"quot":{"kind":"ctor","levelParams":[5],"name":3060,"type":18279}}
  {"quot":{"kind":"lift","levelParams":[5,132],"name":3061,"type":18293}}
  {"quot":{"kind":"ind","levelParams":[5],"name":3062,"type":18309}}
  ```

#### 5.4.6 `inductive`（1,771 次 —— **原子打包整个 Mutual/Nested 块！**）
* ⚠️ **重大规格事实**：NDJSON v3.1.0 **不存在**独立的顶层 `"ctor"` 或 `"rec"` 记录！所有 `types`、`ctors`、`recs` 统一打包在一条 `{"inductive": { ... }}` 记录中：
  ```json
  {
    "inductive": {
      "types": [ InductiveVal, ... ],
      "ctors": [ ConstructorVal, ... ],
      "recs":  [ RecursorVal, ... ]
    }
  }
  ```
* **子对象精确字段清单**：
  * **`types[]`**（长度 `1..N`，实测 `1..2`）：
    `name: NameIdx`, `levelParams: [NameIdx]`, `type: ExprIdx`, `numParams: uint`, `numIndices: uint`, `all: [NameIdx]`, `ctors: [NameIdx]`, `numNested: uint`, `isRec: bool`, `isUnsafe: bool`, `isReflexive: bool`
  * **`ctors[]`**（长度 `0..N`，实测 `0..13`，空类型如 `False` 为 `[]`）：
    `name: NameIdx`, `levelParams: [NameIdx]`, `type: ExprIdx`, **`induct: NameIdx`**, `cidx: uint`, `numParams: uint`, `numFields: uint`（实测最高 `200`）, `isUnsafe: bool`
  * **`recs[]`**（长度 `0..N`，实测 `0..3`，恶意 bad 用例可为 `[]` 或夹带额外/孤儿 rec）：
    `name: NameIdx`, `levelParams: [NameIdx]`, `type: ExprIdx`, `all: [NameIdx]`（恶意用例可为 `[]`！）, `numParams: uint`, `numIndices: uint`, `numMotives: uint`, `numMinors: uint`, `rules: [RecursorRule]`, `k: bool`, `isUnsafe: bool`
  * **`recs[].rules[]`**（长度 `0..N`，实测 `0..13`）：
    `ctor: NameIdx`, `nfields: uint`（实测最高 `200`）, `rhs: ExprIdx`
* ⚠️ **顺序陷阱实证（Nested Inductive）**：
  * `recs[]` **并不保证主递归子 `I.rec` 排在第 0 位，也不保证按 `rec, rec_1, rec_2` 递增排序！**
  * 实测铁证：`good/init-prelude.ndjson:10656` (`Lean.Syntax`, `numNested = 2`) 的 `recs` 顺序为 **`[Lean.Syntax.rec_2, Lean.Syntax.rec, Lean.Syntax.rec_1]`**！
  * `bad/bugs/nested-name-capture.ndjson:394` (`Shadow`, `numNested = 1`) 的 `recs` 顺序为 **`[Shadow.rec_1, Shadow.rec]`**！
* 真实原文样例（单归纳 `Eq`，`good/bugs/nat-log2-not-native.ndjson:60`）：
  ```json
  {"inductive": {"ctors": [{"cidx": 0, "induct": 1, "isUnsafe": false, "levelParams": [2], "name": 9, "numFields": 0, "numParams": 2, "type": 12}], "recs": [{"all": [1], "isUnsafe": false, "k": true, "levelParams": [11, 2], "name": 10, "numIndices": 1, "numMinors": 1, "numMotives": 1, "numParams": 2, "rules": [{"ctor": 9, "nfields": 0, "rhs": 41}], "type": 37}], "types": [{"all": [1], "ctors": [9], "isRec": false, "isReflexive": false, "isUnsafe": false, "levelParams": [2], "name": 1, "numIndices": 1, "numNested": 0, "numParams": 2, "type": 6}]}}
  ```

---

## 六、对 `src/types.rs` 冻结契约的红队审计预警（致 0 号总控）

对照当前 `/root/fast-lean-kernel/src/types.rs`（只读审阅，未作任何修改），本次规格考古发现 **1 处 P0 级架构契约缺口** 与 **4 处 P1/P2 对齐要点**：

1. **【P0 — 强烈建议 0 号修订 `Decl`】`inductive` 原子块边界不可拆平！**
   * 现状：`src/types.rs:257-259` 将归纳相关声明拆成三个平级变体：`Decl::Inductive(InductiveInfo)`、`Decl::Constructor(ConstructorInfo)`、`Decl::Recursor(RecursorInfo)`。
   * 致命隐患：NDJSON v3.1.0 把同一 mutual/nested 块的 `(types, ctors, recs)` 打包在同一条 `{"inductive": ...}` 中。98 个 `bad/` 中有 **5 个顶级 Soundness 漏洞**（`bugs/inductive-forged-all`、`bugs/inductive-split-all`、`bugs/orphan-rec`、`other/extra-rec`、`other/orphan-ctor`）专门攻击“块归属边界丢失 / 拆平后按 `all` 聚合”的校验器！
   * 建议方案：在 `Decl` 中新增 `Decl::InductiveBlock { types: Box<[InductiveInfo]>, ctors: Box<[ConstructorInfo]>, recs: Box<[RecursorInfo]> }`（保留 `InductiveInfo`/`ConstructorInfo`/`RecursorInfo` 供环境 `ConstMap` 存储），1 号原样送给 3 号整体原子校验（验证 `types` 的 `all` 一致性、`ctors` 与 `recs` 集合与内核推导结果**双向严格一致**，零多余、零遗漏、零孤儿）！
2. **【P1 — `unsafe`/`partial` 声明的 Arena 退出码契约】**
   * `bad/tutorial/140_falseFromUnsafe.ndjson` 与 `141_falseFromPartial.ndjson` 位于 **`bad/`** 测试集中（要求 `exit 1 = Rejected`，若返回 `Declined = exit 2` 则不算拦截得分！）。
   * 同时 `good/` 中存在 `sorryAx`、`foo`、`aProp`、`propext`、`Quot.sound`、`Classical.choice` 等普通 `axiom`（均 `isUnsafe: false`），**绝不可**把普通 `axiom` 判为 `Declined`！
   * 建议：仅对 `Lean.trustCompiler` / `Lean.ofReduceBool` / `Lean.ofReduceNat` 等编译器信任扩展返回 `Declined`；对 `safety: Unsafe | Partial` 或 `isUnsafe: true` 的声明，按官方内核语义**不向安全环境注册（或安全声明引用它时直接 `Rejected`）**，确保稳拿 `140/141` 的 `exit 1`。
3. **【P1 — `ExprHot::loose_bvar_range: u16` 饱和不变量】**
   * `src/types.rs:132` 使用 `u16` 且饱和于 `u16::MAX`（65535）。实测当前 266 文件最大 `bvar` 为 `3999`，但红队后续压力测试会构造深度 > 65535 的项。2 号使用 `loose_bvar_range` 做优化时：
     * `== 0` 严格等价于 closed（可放心用于所有剪枝）；
     * `== u16::MAX` 必须视作“保守未知上界”，不可假设所有松散变量 `< 65535`。
4. **【P2 — 字段命名映射差异速查】**
   * `ConstructorInfo::indep_ind` (`src/types.rs:196`) ↔ NDJSON 键名是 **`"induct"`**；
   * `expr_flags::NON_DEP_LET` (`src/types.rs:98`) ↔ NDJSON 键名是全小写 **`"nondep"`**；
   * `ExprHot::LetE` (`src/types.rs:121`) 不保存 binder `name`（内核语义透明，完全合理），1 号解析 `letE.name` 时仅需验证该 `NameIdx` 存在即可丢弃。
5. **【P2 — `NameNode::Num.n: u64` 与大数防御】**
   * 实测 `in.num.i` 最大为 `4,283,319,217`（安全落在 `u64` 内），但理论上是 Lean `Nat`；1 号解析 `u64` 溢出时必须返回 `ParseError` 而非回绕。

---

## 七、给 1 号零拷贝手写解析器的实现 Checklist

1. **首行检查**：解析 `{"meta": ...}`，校验 `format.version == "3.1.0"`。
2. **零拷贝词法器**：直接基于 `&[u8]` 切片操作（`memmap2` + `memchr`）；支持跳空白、按任意键序解析对象、完整 RFC 8259 字符串反转义（无 `\` 时零拷贝借用 `&str`）。
3. **三张独立 raw-ID 映射表**：`in_map` 预置 `0 -> NameId(0)`、`il_map` 预置 `0 -> LevelId(0)`、**`ie_map` 初始为空**；采用 Hybrid Dense Vec + Overflow FxHashMap 兼容稀疏跳号与乱序。
4. **单遍流式交错消费**：遇到 `in`/`il`/`ie` 立刻 intern 入 Tier-1 Arena（`lam`/`forallE`/`letE` 的 Hash-Consing 必须忽略 `binderName`/`binderInfo`！）；遇到声明立刻产出 `Decl`（保持 `inductive` 块原子性）。
5. **验收门槛**：必须对全部 `140 good + 98 bad + 28 arena = 266` 个真实 `.ndjson` 文件达到 **100% 零错误解析**（`sparse-name-index` 与 `level-index-out-of-order` 与 `nat-shift-huge` 与 `str-lit-utf8` 与 `nested-name-capture` 均零报错），且不 panic。
