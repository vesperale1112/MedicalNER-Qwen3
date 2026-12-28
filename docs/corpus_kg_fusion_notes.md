# 全量语料（73,714 篇）跨文档知识融合与证据分级记录（P0）

> 记录日期：2026-12-28
> 适用数据：Schema 1115 全量语料推理产物（主干 `outputs/corpus_kg_extraction/qwen4_35b_schema1115_vllm/merged_predictions.jsonl`，对照 `outputs/corpus_kg_extraction/qwen3_8b_v2_ep2_schema1115_vllm/merged_predictions.jsonl`）
> 目标：记录从“单篇文档级抽取 JSONL”走向“可入库、可检索医学知识图谱”之前必须解决的 P0 问题与实测基线统计。

---

## 0. 输入语料与全量推理基线快照

输入语料为跨库去重后的 **73,714 篇**文献（PubMed 37,636 / Embase 35,679 / Cochrane 399；`KEEP` 73,316 / `REVIEW` 398；其中含临床试验注册摘要 `is_registry_summary` 6,704 篇）。两份全量推理结果 ID 100% 对齐，**Schema 1115 本体合规率均为 100%**（0 非法标签、0 非法签名、0 悬空端点、0 自环、0 空证据）：

| 指标                              |               `Qwen3-8B v2_ep2` (vLLM) |                           `Qwen4-35B-A3B` (vLLM merged) |
| :-------------------------------- | ---------------------------------------: | --------------------------------------------------------: |
| 完整完成篇数（完成率）            |             72,787 / 73,714 (`98.74%`) |                    **73,649 / 73,714 (`99.91%`)** |
| 失败篇数                          |  927（非法记录 836 /`missing_eos` 91） |    **65**（`missing_eos` 36 / 实体失败或截断 29） |
| 推理期丢弃非法记录                |                       1,716 条（838 篇） | 937 条（493 篇，主要为 `unknown_entity_reference` 632） |
| Schema 1115 覆盖度                | 18/18 实体 · 50/55 关系 · 107/124 签名 |        **18/18 实体 · 53/55 关系 · 118/124 签名** |
| 实体实例 / 唯一节点（casefold）   |           691,559（篇均 9.50） / 198,773 |                 **759,595（篇均 10.31） / 240,264** |
| 关系实例 / 唯一三元组（casefold） |           315,405（篇均 4.33） / 240,940 |                  **400,980（篇均 5.44） / 308,632** |
| 完成篇零关系占比                  |                      5,315 篇 (`7.3%`) |                             **2,598 篇 (`3.5%`)** |

> **主干选型**：`Qwen4-35B-A3B` 完成率、KG-40 精度与长尾覆盖（经 `merged_with_gpt62_1000` 补强，`Predisposing Factor`、`Prognosis`、`diagnosed_with`、`improved_by`、`relieved_by`、`increases_probability_of` 等较 `Qwen3-8B` 提升 20×–697×）全面领先，后续知识融合默认以 **`Qwen4-35B-A3B`** 为主干展开。

---

## 1. P0-1：跨文档实体归一化与概念链接（核心重点）

### 1.1 实测碎片化现状

推理流水线虽已内置文档内 Stage 1.5 规范化（[`agent/semantic/canonicalize.py`](../agent/semantic/canonicalize.py)），但**跨文档**未对齐，导致实体节点和三元组严重碎裂：

- **纯表层字符串归一化收敛有限**（Qwen4-35B）：
  - 实体唯一数：原始 `255,415` → 小写 `240,270` → 去标点/连字符 `233,554` → 简单单复数 `228,349`（仅压缩 ~10.6%）。
  - 三元组唯一数：原始 `326,344` → 小写 `308,633` → 简单单复数 `300,697`。
- **91% 三元组呈单篇孤岛分布**（Qwen4-35B 小写去重 308,633 条）：
  - `doc_freq = 1`：**280,938 条（`91.0%`）**
  - `doc_freq = 2–4`：22,533 条（`7.3%`）
  - `doc_freq = 5–9`：3,375 条（`1.1%`）
  - `doc_freq = 10–49`：1,621 条（`0.5%`）
  - `doc_freq ≥ 50`：166 条（`0.05%`）
- **高频头部即存在明显裂变**（同一医学概念被拆成多个独立节点）：
  - 括号缩写与全称/简称分离：`pittsburgh sleep quality index`（683）vs `pittsburgh sleep quality index (psqi)`（551）；`insomnia severity index`（685）vs `insomnia severity index (isi)`（365）；`mini-mental state examination`（528）vs `mmse`（372）；`transcranial direct current stimulation`（393）vs `transcranial direct current stimulation (tdcs)`（431）。
  - 英美拼写与同义命名：`cognitive behavioral therapy` vs `cognitive behavioural therapy`；`depression`（9,230）vs `major depressive disorder`（3,963）；`older adults` vs `elderly patients`；`female sex` vs `female gender`。
  - **跨类型重名（`Disease` vs `Symptom`）**：`anxiety`（Disease 3,760 / Symptom 6,421）、`depression`（Disease 9,230 / Symptom 4,884）、`insomnia`（Disease 2,512 / Symptom 1,376）在两类实体中均位居 Top 10。

### 1.2 落地规划

1. **第一层（确定性规则扩展，零模型依赖）**：复用并升级 [`agent/semantic/canonicalize.py`](../agent/semantic/canonicalize.py) 与 [`benchmarks/framework/alignment.py`](../benchmarks/framework/alignment.py) 的已验证规则至**全语料级**：
   - 基于全语料高置信度文档内 `(Long Form, Short Form)` 统计构建全局缩写映射表（优先覆盖 `PSQI`、`ISI`、`PANSS`、`MMSE`、`HAMD`、`PHQ-9`、`BDI`、`CBT`、`ECT`、`rTMS`、`tDCS`、`MDD`、`ADHD`、`PTSD`、`OCD`、`ASD` 等高频词），严守不盲删剂量/人群/分期限定括号的边界；
   - 统一英美拼写（`behaviour/behavior`、`randomised/randomized`、`anaesthesia/anesthesia` 等）、连字符、单复数、类型限定尾部包装词及药物盐基/剂型合并。
2. **第二层（受控医学本体链接，按实体类型分层）**：
   - **`Disease`**：对齐挂载到本项目已校验的 **WHO ICD-11 第 06 章**标准疾病骨架（补充 MeSH/UMLS 别名表，区分精确等价与上下位）；
   - **`Medication` / `Symptom` / `Assessment Scale`**：优先链接至 **RxNorm / MeSH / UMLS**（头部高频 Top-500 结合词典 + SapBERT 候选召回后做人工冻结确认，形成可复现的 `alias_map`）；
   - **组合型/非词表类实体**（`Treatment Plan`、`Patient`、`Guideline`、`Assessment Dimension`）：以确定性词形归一 + 保守聚类为主，保留原始表层别名数组 `aliases`，不强行塞入不匹配的 CUI。
3. **跨类型重名处理**：保留 `Disease` 与 `Symptom` 的节点类型边界（不跨类型硬并），在图谱层通过标准概念链接或 `related_concept` 显式关联，避免破坏 Schema 1115 的方向与签名约束。

---

## 2. P0-2：噪声治理与孤立节点分层

### 2.1 临床试验对照组占位词统计与治理

RCT / 临床试验摘要中反复出现的对照臂占位短语（如 `treatment as usual`、`usual care`、`healthy controls`、`placebo`、`sham *`、`waitlist`）被模型抽为高频实体（在 Qwen4 与 Qwen3 中 `treatment as usual` 均冲到全库 `Treatment` 第 1 名）。

#### 全量实测对比（`Qwen3-8B` vs `Qwen4-35B`）

| 维度                                      |                  `Qwen3-8B v2_ep2` (72,787 篇) |                     `Qwen4-35B-A3B` (73,649 篇) |
| :---------------------------------------- | -----------------------------------------------: | ------------------------------------------------: |
| **对照组实体实例（占全实体）**      |                               3,661 (`0.529%`) |                      **4,340 (`0.571%`)** |
| **波及篇数（占完成篇）**            |                             3,501 篇 (`4.81%`) |                    **4,122 篇 (`5.60%`)** |
| **实际连边三元组（占全关系）**      |           434 条 (`0.138%`，276 篇；8.3% 连边) | **764 条 (`0.191%`，496 篇；12.6% 连边)** |
| ├─`TAU / usual / standard care`       |                  3,020 实体 / 325 边（2,920 篇） |         **3,334 实体 / 533 边（3,223 篇）** |
| ├─`sham *`（假刺激/假针灸等）         |             **438 实体（420 篇）** / 54 边 |              436 实体（404 篇） /**110 边** |
| ├─`healthy controls / control group`  |                         94 实体（94 篇） / 14 边 |       **383 实体（381 篇） / 38 边（4×）** |
| ├─`placebo`                           |                         87 实体（79 篇） / 38 边 |     **140 实体（129 篇） / 82 边（1.6×）** |
| └─`waitlist / no-treatment`           |                          22 实体 / 3 边（22 篇） |                 **47 实体 / 7 边（45 篇）** |
| **`Treatment` 内占位词占比**      |                       3,072 / 77,530 (`3.96%`) |                        3,488 / 85,079 (`4.10%`) |
| **`Treatment Plan` 内占位词占比** |               **489 / 4,151 (`11.78%`)** |                           444 / 4,486 (`9.90%`) |
| **`Patient` 内占位词占比**        |                          42 / 18,977 (`0.22%`) |                **305 / 29,255 (`1.04%`)** |
| **注册摘要 vs 普通摘要密度**        | `0.1206` vs `0.0435` / 篇（**2.8×**） |  `0.1256` vs `0.0523` / 篇（**2.4×**） |

> **72,729 篇双完成文档配对结果**：至少出现 1 个对照组实体的文档中，**2,627 篇两模型同时抽出**（Q3 独有 868 篇、Q4 独有 1,413 篇）；至少出现 1 条对照组关系的文档仅 Q3 275 篇 / Q4 478 篇（共同 107 篇）。

#### 根因溯源（训练集银标统计）

扫描 [`data/schema1115_two_stage/merged_with_gpt62_1000/train_entities.jsonl`](../data/schema1115_two_stage/merged_with_gpt62_1000/train_entities.jsonl) 确认该现象源于上游训练银标的标注习惯而非小模型幻觉：

- **`base` 训练集（14,033 行，Q3 与 Q4 共用）**：**1,075 行（`7.66%`）** 含对照组实体（共 1,139 次，含 `Treatment: treatment as usual` 178、`usual care` 118、`sham` 90、`Treatment Plan: treatment as usual` 74 等）；
- **`gpt62_1000` 增量集（2,266 行，仅 Q4 使用）**：占比升至 **`11.74%`（266 行 / 292 次）**，且新增较多 `Patient: healthy controls`（28）、`Patient: control group`（10）、`Medication/Treatment: placebo`（30），与 Qwen4 在 `healthy controls`（4×）和 `placebo`（1.6×）上高于 Qwen3 完全一致。

#### 治理策略

由于对照组噪声在关系层占比极低（`< 0.2%`）且词面高度固定，**无需重训或重跑推理**：

- 在后处理融合阶段引入受控对照臂词表与正则规则，对纯对照占位实体打标 `is_comparator = true` 并从临床主图谱默认视图中过滤（对应参与的 434–764 条边移入方法学/质控归档）；
- 对含真实有效疗法的联合短语（如 `CBT plus treatment as usual`）加以区分保护，防止误杀有效干预方案。

---

### 2.2 孤立节点统计与分层策略

对 `Qwen4-35B-A3B` 全量 73,649 篇完成文档统计，总计 **759,595** 个实体实例中有 **294,041 个（`38.71%`）** 在所属文档中不参与任何关系边（游离/孤立节点），各实体类别分布极不均衡：

| 实体类型                   |        游离实体数 |          总实体数 | **游离率** | 建议处理方式                                                                |
| :------------------------- | ----------------: | ----------------: | ---------------: | :-------------------------------------------------------------------------- |
| **`Evidence`**     |  **12,584** |  **12,588** | **100.0%** | **不作为图谱主体节点入库**；沉淀为边的文献溯源属性（DOI/来源/证据句） |
| **`Examination`**  |  **24,519** |  **27,842** |  **88.1%** | 仅将参与关系的节点进主图谱，游离检查项归入文档级索引表                      |
| `Patient`                |            16,230 |            29,255 |            55.5% | 游离人群描述多为入组队列概况，不进主关系图                                  |
| `Assessment Dimension`   |            64,372 |           119,084 |            54.1% | 仅关联量表/疗效边的进入主图谱                                               |
| `Communication Strategy` |                15 |                35 |            42.9% | 低频稀缺类，全量人工复核                                                    |
| `Medication`             |            23,510 |            56,547 |            41.6% | 主图谱保留连边节点；游离节点在全量实体表保留作文献共现检索                  |
| `Treatment`              |            34,841 |            85,079 |            41.0% | 同上（同步剥离对照占位词）                                                  |
| `Guideline`              |               522 |             1,303 |            40.1% | 结合 `recommends` / `has_clinical_guideline` 优先入库                   |
| `Risk`                   |             5,041 |            13,614 |            37.0% | 主图谱保留连边节点                                                          |
| `Disease`                |            49,387 |           152,225 |            32.4% | 主干概念统一挂载至 ICD-11 骨架，连边驱动临床关系                            |
| `Assessment`             |             1,907 |             6,064 |            31.4% | 主图谱保留连边节点                                                          |
| `Symptom`                |            47,033 |           160,580 |            29.3% | 主图谱保留连边节点                                                          |
| `Treatment Plan`         |               994 |             4,486 |            22.2% | 主图谱保留连边节点（剔除 TAU/usual care）                                   |
| `Etiology`               |             2,476 |            15,111 |            16.4% | 高连边率核心类                                                              |
| `Prognosis`              |               149 |             1,004 |            14.8% | 高连边率核心类                                                              |
| `Assessment Scale`       |             9,333 |            65,375 |            14.3% | 高连边率核心类                                                              |
| `Predisposing Factor`    |             1,118 |             9,187 |            12.2% | 高连边率核心类                                                              |
| `Diagnostic Criterion`   |                10 |               216 |             4.6% | 高连边率核心类                                                              |
| **合计**             | **294,041** | **759,595** | **38.71%** | —                                                                          |

> **分层入库原则**：构建两套互补视图——① **关系主图谱（Connected KG）**：仅保留至少关联 1 条有效边的归一化节点，保障图数据库连通性与可视化清晰度；② **全量实体与文献索引表（Entity Mention Store）**：保留文档级全部实体提及与字符偏移，支持全文回溯与实体频率统计。
