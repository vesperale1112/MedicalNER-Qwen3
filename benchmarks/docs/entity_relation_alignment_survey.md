# 知识图谱评测中的实体对齐与关系/结构等价性调研

> 日期：2026-11-23  
> 适用范围：`MedicalNER-Qwen3` 知识图谱抽取 Benchmark 设计与评分框架演进  
> 关联文档：[Benchmark 方案综述](benchmark_review.md) · [40 篇标注与评测全量检查报告](../result/kg40_annotation_benchmark_review.md) · [9 个典型案例可视化](../result/kg40_codex_v3.1_cases.html) · [当前评分器实现](../framework/evaluate.py)

---

## 0. 背景与调研定位

在 [benchmark_review.md](benchmark_review.md) 完成 8 篇核心生物医学与 KG 评测论文梳理的基础上，本项目已完成 40 篇治疗/综述类摘要的三人试标（DHY、尤雅、第三位标注员，基于 [schema1026.xlsx](../../schemas/v3.1.0/schema1026.xlsx)，当前目标 schema 已更新至 [schema1115.xlsx](../../schemas/v3.2.0/schema1115.xlsx)）及 Codex v3.1 草稿对照评测。

全量检查（[kg40_annotation_benchmark_review.md](../result/kg40_annotation_benchmark_review.md)）暴露出一个关键瓶颈：在现有 [`graph` 严格匹配规则](../framework/evaluate.py)（仅对名称做 Unicode NFKC、大小写折叠和空白合并，关系要求有向两端名称、两端类型与关系标签完全一致）下，不仅 Codex 与人工参考的关系 micro F1 偏低（`0.130–0.177`），**三位人工标注员之间两两对比的严格关系 micro F1 也仅为 `0.184–0.334`**（三人并集 1,012 条关系中仅 66 条完全重合）。

结合 [kg40_codex_v3.1_cases.html](../result/kg40_codex_v3.1_cases.html) 的 9 个典型案例，本报告围绕两个最突出、最容易扭曲 Benchmark 公平性的问题，系统调研知识图谱构建（KGC）、生物医学信息抽取（BioNLP）、本体对齐（Ontology Alignment）与语义图评测（Semantic Graph Evaluation）领域的主流解法，并提出面向本项目的分层落地建议：

1. **问题一（实体命名对齐）**：同一现实世界医学实体，因括号缩写、研发代号、单复数或修饰语写法不同而无法匹配，进而引发依附关系的级联失配。
2. **问题二（关系类型、实体类型与图拓扑粒度等价）**：同一医学语义事实，被不同标注者或模型用不同的关系标签、实体类型或图结构（如 2 跳层级展开 vs 1 跳扁平直连、物化节点 vs 直接连边）表达，在逐边同构匹配下被误判为错误。

---

## 1. 本项目案例中的两类失配画像

下表归纳了 [kg40_codex_v3.1_cases.html](../result/kg40_codex_v3.1_cases.html) 中两类问题的具体表现，便于后续将文献方法逐一映射回项目实际数据。

### 1.1 问题一：同一实体命名有出入

| 失配子类型 | 案例示例（来自 9 篇案例页） | 现有严格评分的后果 |
| :--- | :--- | :--- |
| **括号缩写 / 全称混写** | Case 01 (`131854`)：`treatment-resistant depression` vs `treatment-resistant depression (TRD)` vs `Treatment-resistant depression, TRD`；`MADRS` 全称带/不带括号<br>Case 02 (`164994`)：`electroconvulsive therapy` vs `electroconvulsive therapy (ECT)`<br>Case 08 (`131651`)：`digital cognitive behavioral therapy for insomnia` vs `... (CBT-I)` | Case 02 中两端药物与 ECT 联合关系语义明显对应，但对三位标注者的关系 TP 全部为 **0** |
| **研发代号 / 商品名与通用名** | Case 06 (`154547`)：`SPN-812 (viloxazine extended-release)` vs `viloxazine extended-release`<br>Case 07 (`131814`)：`xanomeline-trospium chloride (KarXT)` vs `KarXT: xanomeline-trospium chloride` vs `xanomeline-trospium chloride` | Case 06 中 `somnolence`、`decreased appetite`、`headache` 三条明确一致的 `causes_side_effect` 边全部失配，整篇关系 TP = **0** |
| **单复数 / 轻度词形与修饰差异** | Case 08 (`131651`)：`depressive symptoms` vs `depressive symptom`<br>Case 07 (`131814`)：`acute psychosis` vs `psychosis`<br>Case 03 (`167942`)：`depression` vs `depression as psychiatric comorbidity` | 即使类型和关系完全一致，也会同时产生 1 个 FP 和 1 个 FN |
| **组合型长短语实体改写** | Case 01 (`131854`)：`Treatment Plan` 分别写作 `esketamine nasal spray with an oral antidepressant` / `... administered in conjunction with ...` / `... in conjunction with ...`<br>Case 05 (`128282`)：指南全标题 vs 简称 `American College of Physicians living clinical guideline` | 无法通过简单词典覆盖，几乎必然触发字面不匹配 |

**核心放大机制**：在当前 `graph_relation` 评分键 `(source_type, source_name, relation, target_type, target_name)` 下，**实体名是一切关系的依赖底座**。一篇摘要里核心药物或主疾病名只要多/少一对括号，整篇文章的关系召回就会成片塌方。

### 1.2 问题二：同一语义关系，但关系类型、实体类型或图结构/粒度有出入

| 失配子类型 | 案例示例（来自 9 篇案例页） | 本质原因 |
| :--- | :--- | :--- |
| **层级展开（2-hop）vs 扁平直连（1-hop）** | **Case 03 (`167942`, 帕金森精神共病)**：<br>• 尤雅：`(Symptom) psychiatric symptoms -[is_symptom_of]-> (Disease) Parkinson's disease`，再用 `psychiatric symptoms -[has_subsymptom]-> (Symptom) depression / anxiety / apathy / psychosis`<br>• Codex & 标注员3：`(Symptom) anxiety / apathy / psychosis -[is_symptom_of]-> (Disease) Parkinson's disease` | **路径折叠/展开（Telescoping）**：Schema 同时允许通过总括症状节点建 `has_subsymptom` 层级，又允许具体症状直连疾病，语义上后者可由前者逻辑推出 |
| **实体类型分歧带动关系类型联动** | **Case 03 (`167942`)**：<br>• DHY 将 `depression / anxiety / apathy / psychosis` 全部建为 `Disease`，关系随之变为 `(Disease) Parkinson's disease -[co_occurs_with]-> (Disease) X`<br>• Codex / 尤雅 / 标注员3 至少将 `apathy / anxiety / psychosis` 建为 `Symptom`，关系为 `is_symptom_of` | 医学（尤其精神科）中 **Disease（共病/障碍）与 Symptom（症状/表现）边界天然重叠**，节点类型一旦不同，Schema 约束导致合法关系标签也必然切换 |
| **对称关系的方向不一致** | **Case 03 (`167942`)**：DHY 标 `Parkinson's disease -[co_occurs_with]-> depression`，标注员3 标 `depression as psychiatric comorbidity -[co_occurs_with]-> Parkinson's disease`<br>**v3.1 → v3.2 迁移**：`Treatment -[combined_with]-> Medication` 调整为 `Medication -[combined_with]-> Treatment` | 逻辑上对称的边（如 `co_occurs_with`、`combined_with`、`differentiates_from`、`interacts_with`）在评分器中按**有向边**严格匹配 |
| **物化粒度（Reification）差异** | **Case 01 (`131854`) & Case 07 (`131814`)**：复方或联合用药是直接建成单个 `Medication` 节点连向 `Disease`，还是物化为一个 `Treatment Plan` 节点再通过 `consists_of_medication` 连向各药物 | 同一组合治疗被建模为 1 条边还是 1 个星型子图（N+1 条边） |
| **互逆 / 半互逆关系与证据强度差异** | **Case 02 (`164994`) & Case 06 (`154547`)**：`(Medication) memantine -[investigational_treatment_for]-> (Symptom) cognitive disorders` vs `(Symptom) cognitive disorders -[relieved_by]-> (Medication) memantine`<br>**Case 01 (`131854`)**：`therapeutically_indicated_for` vs `investigational_treatment_for` | Schema 中存在方向相反但语义高度重合的谓词对；同时部分标签承载临床证据等级差异，不能简单一刀切合并 |
| **量表评估客体粒度差异** | **Case 01 (`131854`)**：`MADRS -[evaluates]-> (Symptom) depressive symptoms` vs `MADRS -[evaluates]-> (Disease) major depressive disorder`<br>**Case 02 (`164994`)**：`MMSE -[measures]-> (Assessment Dimension) cognitive function` vs `MMSE -[evaluates]-> (Symptom) cognitive disorders` | 量表直接指向疾病、指向核心症状还是指向抽象评估维度，在临床文献摘要中常互换表述 |
| **患者中介节点 vs 疾病直连** | **Case 05 (`128282`, ACP 抑郁症指南)**：DHY 通过多个细粒度 `Patient` 节点连接 `presents_with` 和 `recommended`；Codex 仅通过 `Guideline -[recommends]-> Treatment/Medication` 表达 | 条件限定（轻度 vs 中重度、初治无效后）是挂在 `Patient` 节点上还是压缩在通用治疗边里 |

---

## 2. 文献调研（一）：知识图谱如何处理“同一实体命名有出入”

在 KG 与 BioNLP 文献中，该问题横跨 **Named Entity Normalization (NEN) / Entity Linking (NEL)**、**OpenKB Entity Canonicalization** 与 **Soft Graph Evaluation** 三个方向。主流做法按确定性和严谨程度可分为四条技术路线。

### 2.1 路线 A：受控医学本体与概念层对齐（NEL → C-RE，生物医学金标准）

生物医学抽取基准最成熟的做法，是**放弃在表面字符串上硬碰硬，改为将实体归一化到外部受控词表的唯一概念标识符（Concept ID）**，再基于概念 ID 评关系。

- **代表基准与系统**：
  - **BioCreative V CDR (2016)** 与 **BioRED (Luo et al., *Briefings in Bioinformatics* 2022)**：疾病、化学物质/药物分别链接到 MeSH / OMIM / NCBI Gene 等标准 ID；关系评测在文档级概念对上完成，同一概念在文中的不同同义写法与缩写统一折叠为同一个 Concept ID。
  - **GutBrainIE (*Findings of EACL* 2026)**（已收录于仓库 `benchmarks/references/`）：显式把评测拆分为四层——**NER**（字符跨度+类型）、**NEL**（跨度+类型+规范概念 URI）、**M-RE**（提及表层关系）与 **C-RE**（概念 URI 层关系）。如 `Parkinson` 与 `Parkinson's disease` 在 M-RE 不匹配，但在 C-RE 下只要链接到同一 URI 即可命中。
  - **Zero-shot Biomedical RE (*WASP* 2025)**（已收录于仓库）：对 CDR / GDA / BioRED 等概念层数据集，允许预测端点匹配金标概念下的**任意已标注表层名**，再统一映射为 Concept ID 去重算关系 F1。
  - **PubTator 3.0 (Wei et al., *Nucleic Acids Research* 2024)** 与 **BERN2 (Sung et al., 2022)**：生物医学文献标准预处理管线，端到端输出实体识别与 MeSH / UMLS / NCBI 等概念归一化结果。
- **核心对齐算法**：
  - **SapBERT (Liu et al., *NAACL* 2021)**：基于 UMLS 同义词图谱进行自对齐对比学习（Self-Alignment Pretraining），将同属一个 UMLS CUI 的不同表层表述、研发代号、俗称与拉丁学名拉近到同一向量簇，在零样本生物医学实体归一化上表现极强（例如把 `SPN-812` / `viloxazine extended-release` 或 `KarXT` / `xanomeline-trospium chloride` 映射到同一标准药物概念）。
  - **KRISSBERT (Zhang et al., *Findings of EMNLP* 2022)**：利用 PubMed 无标注文本与 UMLS 进行知识富集自监督，解决脱离上下文无法消歧的缩写与多义词（如 `MS` 是多发性硬化还是二尖瓣狭窄）。
- **优势与局限**：
  - **优势**：可复现、医学语义严谨、天然支持跨文档图谱融合（正是 [pending.py](../framework/pending.py) 中预留 `link_concepts` 的方向）。
  - **局限**：对本项目 Schema 中的 **词表型实体**（`Disease`、`Symptom`、`Medication`、`Examination`、部分 `Assessment Scale`）覆盖率高；但对 **组合型/非词表实体**（`Treatment Plan`、`Patient`、`Guideline`、`Diagnostic Criterion`、`Assessment Dimension`、`Communication Strategy`），UMLS/SNOMED-CT/ICD-11 中并不存在现成 CUI，单靠词表链接无法解决全部命名差异。

### 2.2 路线 B：文档内缩写提取 + 金标别名簇 + 匈牙利一对一匹配（专克“加括号/缩写”）

针对科技论文和临床摘要中最常见的 `Full Name (ABBR)` 和共指变体，NLP 与 KG 基准有一套高精度的标准组合拳：

1. **文档级缩写-全称对提取（Abbreviation Detection）**：
   - **Schwartz-Hearst 算法 (PSB 2003)** 与 **NCBI Ab3P (Sohn et al., *BMC Bioinformatics* 2008)** 是生物医学文本处理中几乎标配的轻量级工具。它们不依赖训练数据，专门从当前原文中提取 `(Long Form, Short Form)` 括号定义对（例如从摘要正文识别出 `treatment-resistant depression` ↔ `TRD`、`electroconvulsive therapy` ↔ `ECT`、`SPN-812` ↔ `viloxazine extended-release`），并给出伪精确度（pseudo-precision）置信分。
   - 借助原文内锚定的 `(LF, SF)` 映射表，可以精确识别出：`"treatment-resistant depression (TRD)"`、`"treatment-resistant depression, TRD"`、`"treatment-resistant depression"` 和 `"TRD"` **在这篇文档里指向同一实体**。
2. **金标侧存储“别名簇（Alias Cluster）”而非单一字符串**：
   - **DocRED / Re-DocRED (*EMNLP* 2022)**：每个文档级实体本身就是一个共指提及集合（mention cluster），所有同义提及与缩写天然归属于同一实体槽位。
   - **Schema-Constrained Evaluation Framework (Ilves et al., *KG-LLM @ LREC* 2026)**（已收录于仓库）：对实体名做 Unicode、大小写、空白和标点规范化后，采用**分级匹配**——先精确匹配规范名（Canonical Name），未中再匹配预设别名表（Alias Set），两者均计 TP；子串重合仅单独记为边界诊断信息，不直接算正确。
3. **匈牙利算法（Hungarian Algorithm）强制一对一匹配**：
   - 在引入别名或软匹配后，最怕出现“一个宽泛预测同时命中多个金标实体/关系”导致刷分。*Schema-Constrained Evaluation Framework (2026)* 等近期评测框架普遍采用 **二分图最大权匹配（Hungarian Algorithm / `scipy.optimize.linear_sum_assignment`）**，保证每个金标项最多只被匹配一次，消除重复计分和顺序依赖。

> **关键警示（为什么不能无脑用正则删除括号）**：  
> 医学文献中的括号并非全是同义缩写，常见反例包括：剂量规格（`esketamine (56 mg)` vs `esketamine (84 mg)`）、亚型/分期限定（`major depressive disorder (acute phase)`）、统计量或给药途径（`memantine (tablet)`）。因此文献普遍强调：**只能合并经过原文缩写定义提取（Schwartz-Hearst / Ab3P）或人工审定的等价别名**，绝不能粗暴剥离所有括号。

### 2.3 路线 C：抽取后规范化与语义聚类（Post-hoc Canonicalization，LLM-KG 主流范式）

由于 LLM 生成式抽取天然存在表层词形发散（单复数、介词、缩写、冠词），2024–2026 年的 LLM 知识图谱构建研究普遍将“抽取”与“规范化/实体消解（Entity Resolution）”解耦：

- **CESI (Vashishth et al., *WWW* 2018)**：OpenKB 实体规范化奠基工作。结合外部知识库边信息（side information）与图结构嵌入做层次聚类，并**明确把括号/缩写等价作为 `must-link` 强约束**喂给受限聚类算法。
- **EDC — Extract, Define, Canonicalize (Zhang & Soh, *EMNLP* 2024)**：提出三阶段框架——① 自由抽取三元组（Extract）；② 为抽出的每个实体/关系生成上下文自然语言定义作为语义锚点（Define）；③ 利用定义向量检索 + LLM 判别，将其归并到目标 Schema 或自建标准名（Canonicalize）。
- **iText2KG (Lairgi et al., 2024)**：面向增量式 KG 构建，通过句向量余弦相似度 + 并行原子合并算法，高效解决跨段落重复实体的名称合并问题。
- **KGGen (Mo et al., *NeurIPS* 2025)**：针对 OpenIE / GraphRAG 生成图谱过于稀疏、重复节点泛滥的问题，设计了**迭代式上下文感知 LLM 实体与边聚类（Iterative Clustering & Aggregation）**，系统性地合并单复数（如 `depressive symptom` vs `depressive symptoms`）、时态、大小写、缩写和近义短语，推举一个规范代表节点并保留完整别名映射。
- **MedGraphRAG / Co-MedGraphRAG / LightRAG 医疗实践**：医疗 GraphRAG 工程中通常采用三步保守合并管线：
  1. **Blocking（分桶阻断）**：仅在同一粗实体类型（如同为 `Disease` 或同为 `Medication`）内产生候选对，避免跨类型错并及 $O(N^2)$ 开销；
  2. **Multi-Signal Scoring（多信号打分）**：联合医学词表别名 + 实体描述向量相似度 + 局部邻居拓扑重合度；
  3. **Conservative Merging + Provenance（保守合并与溯源）**：保留规范主节点与 `alias` / `SAME_AS` 边，不静默销毁原始表层字符串，便于人工审计和回滚。

### 2.4 路线 D：分级软匹配评分（Exact / Partial / Soft Semantic F1）

部分通用文本到图谱基准在评估器内部直接引入软匹配作为补充指标：
- **WebNLG / EDC (*EMNLP* 2024)**：在 WebNLG 和 REBEL 上并行报告 **Strict**（全字段精确）、**Exact**（忽略次序/类型格式细节）与 **Partial**（token 重叠/部分跨度匹配）三组 P/R/F1。
- **S2match (Opitz et al., *ACL* 2020)** 与 **SMATCH++ (Opitz, 2023)**：针对 AMR 语义图比对中传统 SMATCH 对同义概念全盘判零的缺陷，S2match 引入基于词向量的连续软相似度，SMATCH++ 则用整数线性规划（ILP）替代启发式爬山法，确保找到全局最优节点对齐。
- **行业共识**：在医学等高风险领域，**Embedding 软匹配只能作为错误诊断或候选召回辅助，绝不能直接取代严格/概念级主指标**——因为高相似度向量经常把临床意义不同的近义词或同类药物（如 `olanzapine` vs `quetiapine`、`major depressive disorder` vs `treatment-resistant depression`）误判为等价。

### 2.5 问题一四类方案对比汇总

| 方案 | 代表工作 | 解决的命名差异 | 确定性与可复现性 | 对组合型长实体的适用性 | 在 Benchmark 中的推荐角色 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. 受控词表 / CUI 链接** | BioRED, GutBrainIE, PubTator 3.0, SapBERT, KRISSBERT | 缩写、研发代号、同义词、单复数 | 高（锁定词表版本后可完全复现） | 弱（`Treatment Plan` / `Patient` / `Guideline` 无 CUI） | **概念层主指标（C-RE / NEL）核心底座** |
| **B. 文档内缩写提取 + 金标别名簇 + 匈牙利匹配** | Schwartz-Hearst, Ab3P, DocRED, LREC 2026 | 括号缩写、逗号/冒号附带简称、金标已登记的常见改写 | 极高（规则 + 冻结别名表，100% 确定性） | 中~高（经人工仲裁可将长短语等价表达写入别名簇） | **最契合本项目现阶段 40 篇试标/金标的主力方案** |
| **C. Post-hoc 语义聚类 / 规范化** | CESI, EDC, iText2KG, KGGen, MedGraphRAG | 开放域同义表述、词形变化、跨段碎裂节点 | 中（依赖模型或阈值） | 高 | **更适合作为“模型抽取管线后处理”或“标注仲裁前的辅助建议”** |
| **D. 向量/词面软匹配 F1** | WebNLG Partial, S2match, SMATCH++ | 轻微拼写、词形、近义词 | 中（对阈值敏感） | 中（容易对修饰词差异过度宽容） | **仅作辅助诊断与误差归因，不作主榜单排名依据** |

---

## 3. 文献调研（二）：知识图谱如何处理“同一语义但关系类型/结构/粒度有出入”

你提到的 Case 03 (`167942`) 现象——有人把 `psychiatric symptoms` 当作 `Symptom` 连向 `Parkinson's disease`，再把具体症状挂在其 `has_subsymptom` 下；有人直接把具体症状用 `is_symptom_of` 连向 `Parkinson's disease`；还有人把它们标为 `Disease` 并用 `co_occurs_with` 连接——在知识图谱与知识表示文献中对应四个经典议题：

1. **路径折叠/展开（Granularity / Telescoping）**：1-hop 直接边 vs 2-hop 层级路径；
2. **物化粒度差异（Reification Granularity）**：单边/单节点 vs 中介事件/方案节点子图；
3. **模式异构与类型耦合（Schema Heterogeneity & Class-Property Coupling）**：实体分类不同导致关系谓词联动变化；
4. **逻辑对称、互逆与蕴含（Symmetry, Inversion & Predicate Entailment）**。

学术界针对这类问题主要有四类解决范式。

### 3.1 范式 A：本体逻辑公理与演绎闭包（OWL Property Chains & Deductive Closure）

这是**最严谨、确定性最高、最直接对口 `has_subsymptom` + `is_symptom_of` 问题**的方法。

- **学术来源**：
  - **OAEI（Ontology Alignment Evaluation Initiative）Complex Alignment Track（复杂本体对齐赛道）**：专门研究超越 1:1 映射的 **1:n / m:n 复杂对齐**（如一条关系边等价于一条属性链路径或带限制的类表达式），采用 EDOAL 语言描述，通过 MELT 框架评测；配套的 **BeyondEquivalence Track** 则处理上下位（broader/narrower）而非严格等价的对齐。
  - **OWL 2 RL 推理与演绎闭包（Deductive Closure / Materialization）**：在语义网中，两个表述形式不同但逻辑等价的图，在应用本体的 TBox 公理（`SymmetricProperty`、`inverseOf`、`subPropertyOf`、`propertyChainAxiom`）做**物化闭包展开**后，核心推理事实集合会重合。
  - **Entailment Graphs（谓词蕴含图）**：学习谓词之间的方向性蕴含关系（如 $r_1 \Rightarrow r_2$），在评测中给予被逻辑蕴含的预测以合理得分。
  - **SMATCH++ (Opitz, 2023)**：强调在图结构对齐之前，必须先执行**无损图规范化（Canonical Graph Normalization）**，消除由物化、逆边或冗余中间结构带来的虚假差异。
- **直接映射到本项目 Schema（[v3.1](../../schemas/v3.1.0/schema1026.xlsx) / [v3.2](../../schemas/v3.2.0/schema1115.xlsx)）的具体公理清单**：

  梳理你们两版 Schema 的全部 60–74 条关系定义后，逻辑等价规则可以严格分为**三档（强确定性 / 受控弱对齐 / 医学禁区）**：

  1. **第一档：高确定性逻辑公理（可直接用于 Closure-Level 评测）**
     - **对称边无向规范化（`owl:SymmetricProperty`）**：
       - `Disease --[co_occurs_with]--> Disease`（直接解决 Case 03 中 `PD → depression` 与 `depression → PD` 的方向失配）
       - `Disease --[differentiates_from]--> Disease`
       - `Medication --[interacts_with]--> Medication`
       - `Medication / Treatment / Treatment Plan --[combined_with]--> Medication / Treatment / Treatment Plan`（直接兼容 v3.1 到 v3.2 的 `combined_with` 方向调整）
     - **严格互逆对统一方向（`owl:inverseOf`）**：
       - `Symptom(A) --[precedes]--> Symptom(B)` $\iff$ `Symptom(B) --[follows]--> Symptom(A)`
       - `Patient(P) --[contraindicated_for]--> X` $\iff$ `X --[contraindicated_in]--> Patient(P)`（$X \in \{\text{Medication}, \text{Treatment}, \text{Treatment Plan}\}$）
       - `Guideline(G) --[based_on]--> Evidence(E)` $\iff$ `Evidence(E) --[recommended_by]--> Guideline(G)`
     - **症状层级属性链（`owl:propertyChainAxiom`，直接解决 Case 03 `psychiatric symptoms` 问题）**：
       - 规则 1（子症状归属传递）：
         $$\text{has\_subsymptom}(X, S) \land \text{is\_symptom\_of}(X, D) \implies \text{is\_symptom\_of}(S, D)$$
       - 规则 2（多级子症状传递）：
         $$\text{has\_subsymptom}(X, Y) \land \text{has\_subsymptom}(Y, Z) \implies \text{has\_subsymptom}(X, Z)$$
       - 效果：评测前对参考图与预测图同时做一次规则物化展开，尤雅的 2 跳结构会自动衍生出 `apathy/anxiety/psychosis/depression -[is_symptom_of]-> Parkinson's disease`，与扁平标注者的直连边实现精确命中；同时，保留“是否抽出中间聚合节点与 `has_subsymptom` 边”作为单独的层级粒度统计。

  2. **第二档：受控近义/弱对齐映射（只能单独记为 Relaxed/Near-Miss，不可混入严格 TP）**
     - `Symptom --[relieved_by]--> M` vs `M --[therapeutically_indicated_for / investigational_treatment_for]--> Symptom`（Case 02/06/08）：方向互逆、语义高度相关，但“获批适应症”“临床试验中评估”与“实证缓解”在循证医学上证据等级不同。
     - `Assessment Scale --[evaluates]--> Disease` vs `Assessment Scale --[evaluates]--> Symptom`（配合 `is_symptom_of`）或 `Assessment Scale --[measures]--> Assessment Dimension`（配合 `associated_with`）（Case 01/02）：反映量表客体抽象层次差异。
     - `Etiology --[contributes_to]--> Disease`（v3.1）vs `Predisposing Factor --[increases_probability_of]--> Disease`（v3.2 新增，直接回应 Case 09 的相关 vs 因果分歧）。

  3. **第三档：医学红线——禁止自动闭包推导的规则（防止把临床错误洗白）**
     - **禁止从复方治疗方案自动下推单一成分疗效**：`Treatment Plan --[consists_of_medication]--> M` $\land$ `Treatment Plan --[therapeutically_indicated_for]--> D` **绝对不能** 自动推出 `M --[therapeutically_indicated_for]--> D`！Case 07 (`131814`) 就是教科书级反例：`KarXT` 由 `xanomeline` + `trospium chloride` 组成，但 `trospium chloride` 仅用于减少外周副作用，单药并不治疗精神分裂症。
     - **禁止无条件沿 `subtype_of` 向上/向下穿透治疗适应症**：获批用于 `treatment-resistant depression (TRD)` 的药物或疗法（如艾司氯胺酮单药/联用）不等于无条件适用于所有 `major depressive disorder (MDD)` 患者。
     - **禁止忽略否定/无显著差异结论把 `combined_with` 推导出疗效**：如 Case 04 (`130406`) 中 DCS 与 ERP 联用但未增强疗效。

### 3.2 范式 B：图转原子事实 + 局部子图语义蕴含（Graph-to-Fact / 2-Hop Subgraph + NLI / LLM-Judge）

当两个图连**实体类型和建模范式都完全不同**（例如 Case 03 中 DHY 的 `(Disease) PD -[co_occurs_with]-> (Disease) apathy` vs 尤雅的 `(Symptom) psychiatric symptoms -[has_subsymptom]-> apathy` vs Codex 的 `(Symptom) apathy -[is_symptom_of]-> PD`），再完善的本体规则也难以穷尽所有跨类型组合。2024–2026 年 KG 评测最主流的破局方向，是将评测目标从“**图是否同构**”转化为“**图是否等价地保留了原文语义事实**”：

1. **KGGen 的 MINE 基准（Measure of Information in Nodes and Edges, Mo et al., *NeurIPS* 2025）**：
   - **设计逻辑**：
     1. 脱离具体三元组写法，先从每篇测试文档提炼并人工核验一组**原子事实陈述（Atomic Facts）**；
     2. 对任意模型生成的 KG，用句向量模型（如 `all-MiniLM-L6-v2` 或医学领域可用 SapBERT/PubMedBERT）检索与每条事实最相关的 Top-$k$ 节点；
     3. 围绕 Top-$k$ 节点向外扩展 **2-hop 邻域子图（two-relation neighborhood）**；
     4. 将该 2-hop 子图交给 **LLM-as-a-Judge**，判断“该子图是否包含并支持这条目标事实”，从而计算事实保留率（MINE Score）。
   - **对本项目的直接启发**：在 MINE 机制下，**1 跳直连、2 跳 `has_subsymptom` 层级展开、复方 `Treatment Plan` 物化子图、甚至 `Disease + co_occurs_with` 与 `Symptom + is_symptom_of` 的轻微视角差异，只要核心语义事实都在 2-hop 子图内可推导出来，就不会因为图拓扑不同而被判零分**。同时，它还能天然兼容不同模型/标注员之间的覆盖粒度差异。
2. **自然语言推理（NLI）与双向蕴含评测**：
   - **RefChecker (Amazon Science, 2024)** 与 **GraphEval (2024)**：将知识表示拆解为原子三元组/子图，结合 NLI 模型判断每个三元组相对于参考或原文是 `Entailment`（蕴含）、`Neutral`（无依据）还是 `Contradiction`（矛盾）。
   - **SEM-F1 / Multilingual KG-to-Text NLI Evaluation (*ACL*)**：把知识图谱线性化（Verbalization）为自然语言句子，通过微调 NLI 模型计算**双向语义蕴含 F1**——预测蕴含于参考/原文算 Precision，参考蕴含于预测算 Recall。
3. **带去偏协议的专用 Graph Judge**：
   - **GraphJudge (Huang et al., *EMNLP* 2025)**：通过知识感知指令微调（KAIT）专门训练开源 LLM 充当 Graph Judge，对抽取出的子图/三元组进行语义真伪判别与去噪，显著优于直接零样本 prompt 通用大模型。
   - **KGEval (MDPI, 2026)** 与 **FinReflectKG-EvalBench (2024–2025)**：针对 LLM-as-a-Judge 常见的位置偏置、冗长偏置和宽松偏置，提出**确定性 `commit-then-justify`（先给二元裁决再写理由）**、固定 Rubric 维度拆解（忠实度、相关性、特异性、逻辑一致性）等评测协议。
   - **Wadhwa et al. (*ACL* 2023)** 与 **Schema-Constrained Evaluation Framework (*LREC* 2026)**：均通过人工复核实证指出，生成式抽取中大量被严格 F1 判为 FP 的三元组其实是“原文支持但金标漏标或换种合法说法”，因此必须结合语义裁判或人工证据抽检，不能把 `1 - Precision` 直接等价于幻觉率。

### 3.3 范式 C：图到图语义嵌入与本体分类学距离（Soft Graph Similarity）

- **代表工作**：
  - **S2match (*ACL* 2020)**：在图对齐中对节点和关系标签引入连续相似度。
  - **Semantic-KG (2025)**：专门利用知识图谱做可控的节点/边/层级扰动，构建用于检验各种语义相似度指标能否区分“结构等价改写”与“事实篡改”的元基准。
  - **Measuring Graph-to-Graph Semantic Similarity in KGs (arXiv 2026)**：指出纯结构指标（如传统图编辑距离、基础 SMATCH）无法捕获语义等价，系统评估了文本化相似度与 KGE 嵌入打分函数（如 `EmbPairSim`、`AvgEmbSim`）。
  - **Taxonomic Distance / Information Content (IC)**：利用本体类/关系层级树上的最近公共祖先（LCA）距离给“细粒度 vs 粗粒度关系”赋部分分。
- **在医学 Benchmark 中的致命风险**：
  - 向量相似度对**临床极性与方向极不敏感**。例如 `"esketamine causes_side_effect nausea"` 与 `"esketamine relieved_by nausea"`、`"DCS enhances ERP"` 与 `"DCS did not potentiate ERP"`、`"contributes_to"` 与 `"associated_with"` 的向量余弦相似度都极高，但临床含义南辕北辙。
  - 因此在医疗知识图谱中，**绝不能用纯 Embedding 相似度给关系打软分**；它仅适合做错误分析聚类或 MINE 流程中的第一步节点召回（Recall Candidates），最终裁决必须交给确定性规则、NLI/逻辑检验或人工。

### 3.4 范式 D：源头治理——生物医学 Schema 约束与唯一建模范式

所有严肃的生物医学标注文献都强调同一条原则：**当人工标注员之间都对同一段文本画出截然不同的图时，首要问题不是“评分器太严”，而是“Schema 允许了过多合法但互不兼容的建模自由度”**。

- **SNOMED-CT / UMLS 标注一致性研究**：文献普遍记录了临床文本中 `Disorder`（疾病）与 `Clinical Finding / Symptom`（症状）的固有模糊性——在精神医学语料中尤为突出（如 `depression`、`anxiety`、`apathy`、`psychosis`）。若不在指南里规定语境判别优先级，人工 IAA（Cohen's $\kappa$）会天然卡死在较低上限，模型和评测器都会无所适从。
- **成熟基准的源头控制做法**（如 **BioRED**、**GoLLIE (*ICLR* 2024)**、**Clinical KG (*BioNLP* 2024)**）：
  1. **将“唯一规范建模规则（Canonical Modeling Rules）”写入指南并直接作为 Prompt 约束**（GoLLIE 思路）：
     - **层级 vs 扁平规则**：明确规定遇到泛称汇总词（如 `psychiatric symptoms`、`adverse events`）且原文列举了具体症状时，是**一律跳过泛称直连具体症状**，还是**一律建层级并在评测期做属性链闭包**；
     - **Disease vs Symptom 裁决优先级**：例如以原文主语境为第一准绳（文中明确表述为 `psychiatric comorbidity` / `disorder` / DSM-ICD 诊断对象时标 `Disease + co_occurs_with`；表述为 `symptoms of X` / `manifestations` / 不良反应表现时标 `Symptom + is_symptom_of`），并在仲裁时统一固化；
     - **复方与治疗方案规则**：例如已形成固定通用名/研发代号的复方制剂（如 `KarXT`）统一建 `Medication`（仅当原文强调多药/药+心理联合策略流程时建 `Treatment Plan`），单药辅助降副作用成分不直接连主病疗效边；
     - **证据强度与否定规则**：明确区分 `therapeutically_indicated_for`（已获批/指南推荐）与 `investigational_treatment_for`（试验评估中），区分 `Etiology -[contributes_to]->`（因果）与 v3.2 新增的 `Predisposing Factor -[increases_probability_of]->`（风险/易感因素），明确阴性结果（如 Case 04 中 DCS 未增效）的标注规范。
  2. **先盲标对齐、再仲裁冻结金标**：单人未仲裁试标只用于暴露指南漏洞和测量 IAA，正式评测前必须经双人独立标注 + 第三人/领域专家仲裁形成唯一冻结金标（`gold`）。

### 3.5 问题二四类范式对比汇总

| 范式 | 代表工作 | 能解决的结构/关系差异 | 确定性 | 临床误判风险 | 推荐定位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. 本体逻辑公理与演绎闭包** | OAEI Complex Track, OWL 2 RL, Entailment Graphs, SMATCH++ | 2-hop `has_subsymptom` vs 1-hop `is_symptom_of`、对称边方向、严格互逆对 | 极高（规则透明、完全可复现） | 极低（只要守住医学红线不滥推） | **最优先纳入自动评分器（Closure-Level F1）** |
| **B. 原子事实 + 2-hop 子图 + NLI/LLM-Judge** | KGGen MINE (NeurIPS 2025), RefChecker, GraphEval, GraphJudge (EMNLP 2025), FinReflectKG-EvalBench | 跨实体类型（`Disease` vs `Symptom`）、复杂物化子图、跨粒度等价、金标漏标识别 | 中（受裁判模型与提示影响） | 低~中（需去偏协议 + 人工抽检校准） | **核心语义层补充指标（Fact Retention / Semantic Entailment）** |
| **C. 图嵌入软相似度** | S2match, Semantic-KG, KGE Graph Similarity | 词汇/局部结构相近的近似匹配 | 中 | **高**（对否定、因果方向、治疗/副作用极性不敏感） | **仅作检索召回与错误聚类，不作最终打分** |
| **D. Schema 与指南唯一范式** | BioRED, GoLLIE (ICLR 2024), Clinical KG, SNOMED 规范研究 | 从源头减少无意义的建模分歧与低 IAA | 极高 | 最低 | **所有自动评测生效的根本前提（L0）** |

---

## 4. 面向本项目 Benchmark 的五层解耦评测方案建议

综合上述调研与仓库现有框架（[evaluate.py](../framework/evaluate.py)、[pending.py](../framework/pending.py)、[review.py](../framework/review.py)），**最稳妥、最符合学术界最新共识的做法，不是用一个“大一统软分数”替换掉现有严格匹配，而是建立 `L0–L4` 五层解耦评测体系**，每一层回答一个清晰正交的问题、并行报告分数：

```text
L0 源头治理：v3.2 规范建模指南 + 双人盲标与第三人仲裁金标（压缩合法多解空间）
 │
 ├──► L1 Strict Graph F1（现有 evaluate.py `graph`）
 │       回答：字面、类型、关系标签、方向全部严格一致时的下界是多少？
 │
 ├──► L2 Entity-Aligned / Concept F1（专解【问题一】）
 │       做法：Schwartz-Hearst/Ab3P 缩写解析 + 审定别名簇 + UMLS/SapBERT CUI（词表类）+ 匈牙利一对一匹配
 │       回答：剥离括号缩写、研发代号和单复数写法差异后，真实实体与关系匹配率是多少？
 │
 ├──► L3 Ontology-Closure F1（专解【问题二】中的逻辑等价）
 │       做法：在 L2 基础上应用确定性本体公理（对称边无向化 + 严格互逆统一 + `has_subsymptom`/`is_symptom_of` 属性链闭包）
 │       回答：剥离“层级展开 vs 扁平直连”与对称方向差异后，逻辑等价的图匹配率是多少？
 │
 └──► L4 Fact-Level 语义蕴含评测 + 人工证据抽检（专解【问题二】的跨类型等价与金标漏标）
         做法：MINE 风格“原子事实 + 2-hop 子图 + 去偏 LLM-Judge/NLI” + 现有 `sample-evidence` 人工原文支持率
         回答：不管建模类型/拓扑如何变化，原文关键医学事实被图保留了多少？额外抽出的边有多少真正被原文支持？
```

### 4.1 推荐实施优先级（贴合当前 40 篇试标现状）

1. **P0（先止血，投入产出比最高）：补齐标注规范关键裁决 + 启动小规模仲裁**
   - 直接以 [kg40_codex_v3.1_cases.html](../result/kg40_codex_v3.1_cases.html) 中的 9 篇案例为范本，敲定 5 条硬规则：① 括号缩写统一写法（如统一纯全称，并在实体字段中单独记录 `aliases`）；② 泛称汇总症状（如 `psychiatric symptoms`）与具体症状的建模范式；③ `Disease` vs `Symptom` 的原文语境判定原则；④ 复方 `Medication` vs `Treatment Plan` 边界；⑤ 因果（`contributes_to`）vs 易感/相关（v3.2 `increases_probability_of`）与试验性/获批治疗的区分。
   - 在仲裁 40 篇形成正式 `gold` 的同时，为每个仲裁实体沉淀 `aliases`（及词表类实体的 `concept_id`）。
2. **P1（评测器确定性升级，纯 Python 零额外模型成本）：落地 L2（别名簇 + 匈牙利匹配）与 L3（本体闭包）**
   - 在不改动现有 `graph` 严格分数的前提下，在 `benchmarks/framework/` 新增可选评测视图：
     - **缩写与别名规范化层**：用 Schwartz-Hearst / Ab3P 自动从每篇原文生成候选缩写映射表，经人工快速确认后冻结为 benchmark 配套 `alias_map.json`（不依赖黑盒模型，100% 可复现），匹配阶段用匈牙利算法确保一对一计分；
     - **本体逻辑闭包层**：按本文第 3.1 节第一档清单，显式配置 `symmetric_relations`、`inverse_relations` 和 `property_chains`（如 `has_subsymptom⁻¹ ∘ is_symptom_of ⊑ is_symptom_of`），严格避开第三档医学禁区，将 L1、L2、L3 三个分数并排输出，立刻就能定量拆解出“到底有多少失分是括号造成的、多少是层级展开造成的、多少是真正抽错”。
3. **P2（生物医学标准化接轨）：接通 `pending.py` 中的 `link_concepts`**
   - 对 `Disease`、`Symptom`、`Medication` 等词表型实体，引入 **SapBERT + UMLS/ICD-11/RxNorm** 做半自动概念链接（高置信自动填、低置信人工核验），激活现有评估器里已经写好的 `nel` 和 `c_re` 任务，与 GutBrainIE / BioRED 形成可比口径。
4. **P3（语义层兜底评测）：试点 MINE 风格的 L4 事实蕴含评测**
   - 从仲裁完成的文章中抽样构建一组人工核验的**原子临床事实清单**，采用“检索 Top-$k$ 节点 → 扩展 2-hop 子图 → 去偏 Judge 判别”的方式测试跨类型/跨结构语义保留率，并用人工盲评子集计算 Judge 与人类专家的 Cohen's $\kappa$ 以校准可靠性。

---

## 5. 参考文献与资料索引

### A. 仓库 `benchmarks/references/` 已有文献（直接相关部分）
1. **GutBrainIE** (*Findings of EACL*, 2026) — 区分 NER / NEL / M-RE / C-RE 四层评分，解决概念级同义与提及级边界混为一谈的问题。
2. **Schema-Constrained Evaluation Framework** (Ilves, Barbu, & Übi, *KG-LLM @ LREC* 2026) — 规范名 + 别名分级匹配、匈牙利算法一对一三元组配对，并实证不完整金标下严格 F1 对 LLM 抽取质量的系统性低估。
3. **BioRED** (Luo et al., *Briefings in Bioinformatics*, 2022) — 概念 ID 级关系评测与逐级拆分指标（实体对 → 关系类型 → 新发现/背景属性）。
4. **Zero-shot Biomedical RE** (*WASP*, 2025) — 概念层评测允许匹配金标概念的任一已标注表层别名后再映射到 Concept ID。
5. **Re-DocRED** (Tan et al., *EMNLP*, 2022) — 文档级共指实体簇（alias cluster）与补漏修订对排名的影响。
6. **MDKG / MDIEC** (*Nature Communications*, 2025)、**Clinical KG** (*BioNLP*, 2024)、**Text2KGBench** (2023) — 精神医学/临床图谱抽取、人工证据支持率与 Cohen's $\kappa$ 一致性评估。

### B. 本次调研补充的关键文献与框架

**实体规范化与生物医学实体链接（问题一）**
- **Schwartz & Hearst (2003)** — *A Simple Algorithm for Identifying Abbreviation Definitions in Biomedical Text*, PSB 2003.（生物医学括号缩写-全称对提取经典算法）
- **Ab3P** (Sohn et al., *BMC Bioinformatics*, 2008) — *Abbreviation definition identification based on automatic precision estimates*.（NCBI 生物医学缩写抽取工具）
- **SapBERT** (Liu et al., *NAACL*, 2021) — *Self-Alignment Pretraining for Biomedical Entity Representations*.（基于 UMLS 的零样本生物医学实体归一化标杆）
- **KRISSBERT** (Zhang et al., *Findings of EMNLP*, 2022) — *Knowledge-Rich Self-Supervision for Biomedical Entity Linking*.（上下文感知的生物医学实体链接与缩写消歧）
- **PubTator 3.0** (Wei et al., *Nucleic Acids Research*, 2024) — *PubTator 3.0: an AI-powered literature resource for unlocking biomedical knowledge*.
- **CESI** (Vashishth et al., *WWW*, 2018) — *CESI: Canonicalizing Open Knowledge Bases using Embeddings and Side Information*.（OpenKB 实体规范化与括号/缩写 `must-link` 约束）
- **EDC** (Zhang & Soh, *EMNLP*, 2024) — *Extract, Define, Canonicalize: An LLM-based Framework for Knowledge Graph Construction*.（抽取-定义-规范化三阶段解耦架构与 Strict/Exact/Partial 评测）
- **iText2KG** (Lairgi et al., 2024) — 增量式 KG 构建与基于向量相似度的原子实体合并。

**关系/结构等价、复杂对齐与语义图评测（问题二）**
- **KGGen & MINE** (Mo et al., *NeurIPS*, 2025, arXiv:2502.09956) — *KGGen: Extracting Knowledge Graphs from Plain Text with Language Models*.（迭代式 LLM 实体/边聚类 + 基于“原子事实 + 2-hop 邻域子图 + LLM-Judge”的 MINE 评测基准）
- **GraphJudge** (Huang et al., *EMNLP*, 2025) — *Can LLMs be Good Graph Judge for Knowledge Graph Construction?*.（实体中心去噪与知识感知指令微调的专用 Graph Judge）
- **OAEI Complex Alignment Track & BeyondEquivalence Track** (MELT / EDOAL) — 本体匹配国际评测中针对 1:n / m:n 路径等价、属性链和上下位关系的复杂对齐标准赛道。
- **S2match** (Opitz et al., *ACL*, 2020) & **SMATCH++** (Opitz, 2023) — 语义图连续软匹配与基于图规范化预处理 + ILP 精确求解的现代图对齐评测框架。
- **RefChecker** (Hu et al., Amazon Science, 2024) & **GraphEval** (2024) — 基于三元组/子图分解与 NLI 的细粒度忠实度与幻觉检测框架。
- **Wadhwa, Amir, & Wallace (*ACL*, 2023)** — *Revisiting Relation Extraction in the era of Large Language Models*.（实证严格字面匹配对生成式关系抽取的系统性低估）
- **GoLLIE** (Sainz et al., *ICLR*, 2024) — 将显式标注指南编码进模型约束以统一抽取范式。
- **FinReflectKG-EvalBench (2024–2025)** & **KGEval (*MDPI*, 2026)** — 面向领域知识图谱的去偏 LLM-as-a-Judge 评测协议（含 `commit-then-justify` 与多维 Rubric）。
- **Semantic-KG (2025)** & **Measuring Graph-to-Graph Semantic Similarity in KGs (arXiv, 2026)** — 通过可控图扰动检验跨结构子图语义相似度指标的有效性。
