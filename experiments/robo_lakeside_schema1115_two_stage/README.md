# Schema 1115 两阶段训练数据与长尾审计

后续补标、数据平衡及训练记录见 [1115 长尾增补版](long_tail/README.md)。下文记录增补前的 1115 基线。

GitHub `main` 和本地都指向 `eb12f74`。两阶段实验从本机 11 月 9 日构建的 schema1026 版本迁移，沿用 `semantic-text-v1` 协议、训练样本成员和每阶段 WHO 与论文各半的比例。新 ontology 来自 [1115 Excel](../../schemas/1115/schema1115.xlsx)，原 Excel 与工作区提供的文件 SHA256 一致。

| 阶段 | 训练样本 | 正例记录 | WHO / 论文 | 最长输入与输出合计 token |
| --- | ---: | ---: | ---: | ---: |
| Entity | 2,670 | 27,798 | 1,335 / 1,335 | 4,735 |
| Relation | 1,664 | 12,354 | 832 / 832 | 6,251 |

迁移将 5 条 `Disease → associated_with_poor_prognosis → Disease` 映射到较宽的 `associated_with_prognosis`，将 9 条 `Treatment → combined_with → Medication` 按 1115 定义改为 `Medication → combined_with → Treatment`。保留原证据，逐条校验两阶段的目标、文本对齐与 8,192 token 上限。[发布清单](STAGE_RELEASE.json)记录各文件哈希与两阶段数据入口。1115 版数据已准备，模型训练及 1115 专用评测尚未运行。已有 1026 模型和评测可在历史实验中复现。

## 长尾补标顺序

以 `来源类型 → 关系名 → 目标类型` 统计 124 种允许的签名。节点表共 18 类，关系表共 73 行，包含 55 个不同关系名。[完整覆盖表](coverage.csv)包含标注数、独立来源组数、WHO 与论文分布、Excel 行号，以及每项最多 5 个新增来源组的样本 ID。

| 优先级 | 数量 | 补标动作 |
| --- | ---: | --- |
| `P0_annotate` | 2 类实体、31 种关系 | 从原文新增正例。首先覆盖 `Predisposing Factor`、`Prognosis` 及其相关边，再补 `Patient → diagnosed_with → Disease`、`Disease → has_clinical_guideline → Guideline` 和 `Assessment Dimension → improved_by → Medication / Treatment / Treatment Plan`。这 31 种签名在现有 dev 标注里也为零。 |
| `P1_review_pool` | 36 种关系 | 当前训练只有 1–4 个独立来源组。按 `additional_pool_sample_ids` 回查原文并复核已有标注。例如 `Guideline → based_on → Evidence` 可以先看 `article:6655`。 |
| `P1_add_sources` | 5 种关系 | 当前训练只有 1–4 个独立来源组，现有训练标注池也没有额外来源组。优先收集新的独立来源。 |

计数按独立来源组判定长尾，5 组是本次审计采用的分界。`article:*` 样本 ID 可在[完整语料的样本清单](../robo_lakeside_schema1026_who_articles_20261109/data/sample_manifest.json)中查找；通过 `sample_sha256` 对应同目录下原始 `train.json` 的记录。正例来自历史标注，新增样本入训前需复核原文证据和关系方向。

完整语料有 6,524 条 train 和 723 条 dev，与清单的逐文件哈希和记录数一致，train 与 dev 的来源组交集为零。从补标候选和覆盖分母中排除了与人工 20 篇评测集按标题、DOI、摘要哈希或试验注册号匹配的 13 条训练池记录，涉及 6 个来源组。两阶段训练文件均无这些记录。另有 1 篇旧 dev 样本与人工评测重合，合并评测时应按来源去重。

属性单独按原始图谱统计。1115 定义的 109 个 `节点类型 × 属性` 中，17 个在训练标注池没有值。现有 Entity 阶段输出类型、原文提及和名称，Relation 阶段输出有向边与证据，属性值需要另行定义监督方式。

## 本地训练入口

`scripts/train_stage.py entities` 和 `scripts/train_stage.py relations` 分别读取对应数据与哈希，写入各自的 adapter 输出目录。可加 `--smoke` 使用独立的冒烟数据与输出目录。使用工作区现有 `.venv` 和 `Qwen3-8B`。`scripts/build_release.py` 可从 1026 的冻结版本重建数据与覆盖表，要求新发布目录中的数据产物不存在。
