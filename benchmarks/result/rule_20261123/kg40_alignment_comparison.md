# KG 40 篇：L1 严格匹配 vs L2 实体对齐 vs L3 本体闭包 评测对比统计

> 生成方式：基于 [`benchmarks/framework/alignment.py`](../framework/alignment.py) 与 [`benchmarks/framework/evaluate.py`](../framework/evaluate.py)，通过 `benchmarks/benchmark.py evaluate --tasks graph graph_aligned graph_closure --include-errors` 对全部 40 篇试标数据运行得出。  
> 数据边界说明：三份人工参考（DHY、尤雅、第三位标注员）均未经过多人仲裁；Codex 草稿并非严格盲态模型输出。本统计用于量化“实体命名差异”与“确定性本体等价结构”对现有严格评分的影响，不直接等同于临床正确率。

## 1. 三档评分口径

| 档位 | 任务名 | 匹配规则 |
| :--- | :--- | :--- |
| **L1 严格匹配** | `graph`（原有） | 实体按类型 + 基础规范名（NFKC / 小写 / 空白）精确匹配；关系按有向两端与标签精确匹配 |
| **L2 实体对齐** | `graph_aligned`（新增） | 在同实体类型约束下，接入文档内缩写/代号解析（Schwartz-Hearst + 药物/量表代号规则，保留临床限定括号）、轻度词形规范化（单复数/冠词/连字符）、显式/外部别名簇，以及匈牙利算法一对一最优匹配；关系在对齐后的实体端点上匹配 |
| **L3 本体闭包** | `graph_closure`（新增） | 在 L2 实体对齐基础上，应用高确定性 Schema 逻辑公理：4 类对称边无向化（`co_occurs_with`、`combined_with`、`differentiates_from`、`interacts_with`）、3 对严格互逆边统一（`follows→precedes`、`contraindicated_for→contraindicated_in`、`recommended_by→based_on`）、以及 `has_subsymptom` 层级属性链投影（`has_subsymptom + is_symptom_of → is_symptom_of`、`presents_with + has_subsymptom → presents_with`）。严守医学红线，不跨实体类型合并，不将复方适应症下推至单一成分 |

---

## 2. 40 篇总体指标汇总（Micro F1 / Macro F1）

### 2.1 Codex 预测 vs 人工参考

| 对照组 | 实体 L1 Micro F1 (TP) | 实体 L2 Micro F1 (TP) | 实体提升 | 关系 L1 Micro F1 (TP) | 关系 L2 Micro F1 (TP) | 关系 L3 Micro F1 (TP) | 关系总提升 | 关系 Macro F1 (L1→L2→L3) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Codex v3.1 vs DHY | 0.3798 (147) | **0.5633 (218)** | +0.1835 | 0.1721 (58) | 0.3234 (109) | **0.3274 (111)** | **+0.1553** | 0.1233 → 0.2383 → 0.2508 |
| Codex v3.1 vs 尤雅 | 0.3270 (103) | **0.5111 (161)** | +0.1841 | 0.1297 (33) | 0.2436 (62) | **0.2593 (66)** | **+0.1296** | 0.0928 → 0.1829 → 0.1914 |
| Codex v3.1 vs 标注员 | 0.4061 (147) | **0.5939 (215)** | +0.1878 | 0.1769 (66) | 0.3378 (126) | **0.3432 (127)** | **+0.1663** | 0.1041 → 0.1826 → 0.1926 |
| Codex v3.2 vs 尤雅 v3.2 | 0.2934 (98) | **0.4671 (156)** | +0.1737 | 0.0766 (21) | 0.1752 (48) | **0.1788 (49)** | **+0.1022** | 0.0690 → 0.1518 → 0.1565 |

**零命中文章数变化（Codex v3.1）**：
- **L1 严格匹配**：40 篇中有 **17 篇** 对三份人工参考关系 TP 全为 0（分别对 DHY/尤雅/标注员为 21 / 27 / 20 篇）。
- **L2 实体对齐**：对三份参考全为 0 的文章骤降至 **5 篇**（分别降至 8 / 18 / 8 篇），直接消除了 12 篇“仅因命名差异造成的假零分”。
- **L3 本体闭包**：对尤雅零命中文章进一步从 18 篇降至 **17 篇**（`167942` 帕金森案例从 0 命中变为 3 命中）。

### 2.2 三位人工标注员两两对照

| 人工两两对照 | 实体 L1 F1 (TP) | 实体 L2 F1 (TP) | 实体提升 | 关系 L1 F1 (TP) | 关系 L2 F1 (TP) | 关系 L3 F1 (TP) | 关系总提升 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DHY vs 尤雅 | 0.5455 (222) | **0.5676 (231)** | +0.0221 | 0.2857 (109) | 0.3014 (115) | **0.3286 (126)** | **+0.0429** |
| DHY vs 标注员 | 0.5463 (248) | **0.5727 (260)** | +0.0264 | 0.3340 (167) | 0.3400 (170) | **0.3507 (175)** | **+0.0167** |
| 尤雅 vs 标注员 | 0.4686 (179) | **0.4895 (187)** | +0.0209 | 0.1844 (77) | 0.1988 (83) | **0.2123 (88)** | **+0.0279** |

> 说明：三位标注员之间实体写法大多都带括号，因此 L2 对人工两两一致性的拉升较温和（+2.1–2.6 pts），而 **L3 对 `DHY vs 尤雅` 关系 TP 净增 +11 条（+2.72 pts）**，主要是因为尤雅高频使用 `has_subsymptom` 层级结构而 DHY 偏向扁平直连。

---

## 3. 九篇展示案例（[`kg40_codex_v3.1_cases.html`](kg40_codex_v3.1_cases.html)）前后变化

下表列出 Codex v3.1 相对三份人工参考在 9 个案例中的关系 `TP` 与 `F1` 变化（格式：`L1 → L2 → L3`）：

| 案例 | 文章 ID | 主题与核心问题 | vs DHY (关系 TP / F1) | vs 尤雅 (关系 TP / F1) | vs 标注员 (关系 TP / F1) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 01 | `131854` | TRD / MADRS 括号缩写 | `4→5→5` (`0.444→0.556→0.556`) | `4→6→6` (`0.400→0.600→0.600`) | `4→7→7` (`0.381→0.667→0.667`) |
| 02 | `164994` | ECT 括号缩写导致原全 0 | `0→3→3` (`0.000→0.545→0.545`) | `0→4→4` (`0.000→0.727→0.727`) | `0→4→4` (`0.000→0.320→0.320`) |
| 03 | `167942` | 帕金森精神共病：`has_subsymptom` 层级 vs 直连 + 类型分歧 | `1→1→1` (`0.091→0.091→0.091`) | **`0→0→3` (`0.000→0.000→0.353`)** | `3→3→3` (`0.429→0.429→0.429`) |
| 04 | `130406` | 难治性 OCD / ERP / DCS | `2→3→3` (`0.308→0.462→0.462`) | `0→0→0` (`0.000→0.000→0.000`) | `0→1→1` (`0.000→0.154→0.154`) |
| 05 | `128282` | ACP 指南（建模粒度与覆盖范围差异） | `0→0→0` (`0.000→0.000→0.000`) | `0→0→0` (`0.000→0.000→0.000`) | `0→1→1` (`0.000→0.056→0.056`) |
| 06 | `154547` | ADHD `SPN-812 (viloxazine extended-release)` 研发代号 | `0→4→4` (`0.000→0.500→0.500`) | `0→4→4` (`0.000→0.471→0.471`) | `0→6→6` (`0.000→0.750→0.750`) |
| 07 | `131814` | 精神分裂症 `KarXT` 缩写 + 复方类型分歧 | `0→6→6` (`0.000→0.750→0.750`) | `0→1→1` (`0.000→0.087→0.087`) | `0→6→6` (`0.000→0.800→0.800`) |
| 08 | `131651` | 孕期失眠 `CBT-I` 括号 + 单复数 | `2→5→5` (`0.211→0.526→0.526`) | `0→0→0` (`0.000→0.000→0.000`) | `2→5→5` (`0.222→0.556→0.556`) |
| 09 | `190928` | 精神分裂症谱系障碍 `SSD` 括号 | `0→2→2` (`0.000→0.667→0.667`) | `0→2→2` (`0.000→0.667→0.667`) | `0→2→2` (`0.000→0.667→0.667`) |

**人工之间 L3 本体闭包最显著的个案改善**：
- `105`（DHY vs 尤雅）：关系 TP `7 → 12`，F1 `0.389 → 0.667`（尤雅的 `acute/chronic symptoms → has_subsymptom` 对齐 DHY 的扁平 `is_symptom_of`）。
- `54260`（DHY vs 尤雅）：关系 TP `0 → 3`，F1 `0.000 → 0.500`（`Severe psychiatric symptoms → has_subsymptom → psychosis / auditory hallucinations / paranoia`）。
- `107246`（DHY vs 尤雅 / 标注员）：DHY vs 尤雅关系 TP `14 → 17`（`0.418 → 0.472`）；DHY vs 标注员关系 TP `18 → 21`（`0.456 → 0.512`，`presents_with + has_subsymptom` 生效）。
- `167942`（尤雅 vs 标注员）：关系 TP `0 → 3`，F1 `0.000 → 0.286`；DHY vs 标注员关系 TP `0 → 1`（对称边 `co_occurs_with` 方向对齐）。

---

## 4. 质量核验与产物索引

- **零误合并核验**：全量审查 40 篇跨全部 6 组对照产生的 112 对非精确实体对齐，确认全部为真实等价表达（括号缩写、研发代号、单复数、冠词与 Unicode 连字符差异）；8 个非缩写临床限定括号（如 `NDWG (≥4%)`、`acute toxicity (in infants)`、`disturbance of consciousness (loss of consciousness)` vs `(twilight state)`）以及修饰型亚类（`difficult-to-treat OCD` vs `OCD`、`concentrated ERP` vs `ERP`、`adolescents with AN` vs `AN`）均未被误合并。
- **详细输出文件**：
  - 逐篇对照 CSV：[kg40_alignment_per_article.csv](kg40_alignment_per_article.csv)
  - 完整 JSON（含逐项 FP/FN 与对齐追踪日志）：
    - [kg40_aligned_codex_v3.1_vs_dhy.json](kg40_aligned_codex_v3.1_vs_dhy.json)
    - [kg40_aligned_codex_v3.1_vs_youya.json](kg40_aligned_codex_v3.1_vs_youya.json)
    - [kg40_aligned_codex_v3.1_vs_annotator_in_progress.json](kg40_aligned_codex_v3.1_vs_annotator_in_progress.json)
    - [kg40_aligned_dhy_vs_youya.json](kg40_aligned_dhy_vs_youya.json)
    - [kg40_aligned_dhy_vs_annotator_in_progress.json](kg40_aligned_dhy_vs_annotator_in_progress.json)
    - [kg40_aligned_youya_vs_annotator_in_progress.json](kg40_aligned_youya_vs_annotator_in_progress.json)
    - [kg40_aligned_codex_vs_youya_v3.2.json](kg40_aligned_codex_vs_youya_v3.2.json)
