# 1115 长尾补标与两阶段训练

对原训练池中已有证据的长尾正例直接复用。其余缺口先用原文关键词、既有节点类型和来源组筛选，再调用 DeepSeek V4.1 Flash 标注。模型提出的候选经过逐字证据、方向、schema 签名校验和第二次模型复核。保留 12 条 NICE 指南与 PubMed 公开摘录作为新增来源，出处记录在[公开来源清单](public_sources.json)。

| 训练指标 | 补标前 | 补标后 |
| --- | ---: | ---: |
| Entity 样本 | 2,670 | 2,673 |
| Relation 样本 | 1,664 | 1,676 |
| 有覆盖的实体类别 | 16 / 18 | 18 / 18 |
| 零样本关系签名 | 31 | 6 |
| 关系签名有至少 5 个独立来源组 | 52 | 81 |

原始 WHO 和论文样本在两个阶段仍各占一半。Entity 各有 1,335 条，另加 3 条公开摘录。Relation 各有 832 条，另加 12 条公开摘录。通过替换常见类重复样本，保留补标样本和各签名最多五组的最低现有覆盖。新增的 `Predisposing Factor` 和 `Prognosis` 分别覆盖 16 和 21 个独立来源组。三条超过 8,192 token 的关系候选进入审计记录。

完整数据名、哈希和训练入口见[平衡后的数据清单](balanced/STAGE_RELEASE.json)。逐项对比见[补标前后覆盖表](balanced/coverage_before_after.csv)，使用 `source_groups_after=0` 查找剩余六项。原先缺值的属性中有 7 项取得 50 条原文属性值，存于对应标注记录。两个 adapter 仍使用三列实体和六列关系的监督格式。

[API 用量](api_summary.json)为 571 次调用、758,302 个输入 token 与 57,824 个输出 token。以高峰无缓存价计算的累计费用上界为 ¥1.979196，调用预算阈值为 ¥12。API Key 由项目的本地 `.env` 读取。

训练入口为 `scripts/run_long_tail_training.py`，先对两个阶段各运行两步冒烟，再独立训练各 3 个 epoch。[训练状态](training_status.json)记录运行阶段与权重验收结果。

评测入口为 `scripts/evaluate_long_tail.py`。双阶段正式权重均通过校验后，按[冻结评测计划](evaluation/PLAN.json)测 64 条与 1026 配对的开发样本、20 篇多人标注论文和 12 条独立来源的 1115 长尾探针。长尾样本另跑一轮已知实体输入，以定位关系阶段的效果。推理在本机执行。

比较两版权重在同一套 1115 提示词与解析规则下的表现，见[固定 1115 的复测报告](evaluation_fixed_1115/REPORT.md)。复测入口为 `scripts/compare_under_schema1115.py`。
