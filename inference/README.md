# Schema 1115 文献推理

直接读取 [去重语料](../data/treatment_related_articles/filtering/rescreen_keep_review_dedup.json) 的 `records` 数组，共 **73,714 篇**。每篇用 `id` 关联结果。

本批次的[全量质量检查](outputs/qwen_audit/README.md)包含两套 Qwen 的逐篇状态和原文证据。[GPT-6.2 Sol 标注说明](outputs/gpt62_sol_200/README.md)记录了 160 篇分层随机样本和 40 篇定向复核样本的选法、模型调用及评分口径。

| 推理方式 | 样例目录 | 提示词 | 输入 | 输出 |
| --- | --- | --- | --- | --- |
| 通用大模型，单次 JSON | [general_LLM_version](examples/general_LLM_version/) | [prompt.txt](examples/general_LLM_version/prompt.txt) | [article.txt](examples/general_LLM_version/article.txt) | [output.json](examples/general_LLM_version/output.json) |
| 本地微调 Qwen，两阶段抽取 | [local_finetuned_models](examples/local_finetuned_models/) | [prompt.txt](examples/local_finetuned_models/prompt.txt) | [article.txt](examples/local_finetuned_models/article.txt) | [output.json](examples/local_finetuned_models/output.json) |

## 语料来源

原始数据在 [data/treatment_related_articles/](../data/treatment_related_articles/)，筛选结果在其 `filtering/` 子目录。

1. `articles.json` 含 252,502 条原始记录。初筛结果为 `filtering/gpt56_luna_article_screening.json`，复筛结果为 `filtering/treatment_article_rescreen.json`。
2. 取复筛 `records` 中 `output.decision` 为 `KEEP`（88,676 条）或 `REVIEW`（451 条）的记录，按 `index` 匹配原文，共 89,127 条。无需再合并初筛文件。
3. [build_rescreen_corpus.py](../scripts/corpus_inference/build_rescreen_corpus.py) 结合 DOI、标题和摘要跨库去重，避免误合并共用 DOI 的会议摘要。去掉 15,413 条重复记录后得到 `filtering/rescreen_keep_review_dedup.json`。

## 通用大模型单次抽取

将 `examples/general_LLM_version/prompt.txt` 作为系统消息，按同目录下 `article.txt` 的格式提供用户消息。用 `title` 和 `doi` 填写书目信息中的 `title` 和 `DOI`，空一行后在 `Abstract:` 下放入 `abstract`。模型一次返回包含 `entities` 和 `relations` 的 JSON 对象。

样例输出取自 [GPT-6.2 标注集](../data/schema1115_two_stage/gpt62_1000/annotated_1000.json) 中 `index=216760` 的 `graph`。校验后保留了全部 5 个实体和 4 条关系，实体 ID 已统一为 `ent_…`。

## 本地微调 Qwen 两阶段抽取

[inference/prompt.txt](prompt.txt) 与 `examples/local_finetuned_models/prompt.txt` 相同。两段模板分别使用，方括号标题仅作分隔。将 `text`（标题 + 空行 + 摘要）按每窗最多 3,200 字符、相邻窗口重叠 600 字符切分，两段的 `{{ARTICLE_TEXT}}` 都填当前窗口的原文。

1. **实体抽取**返回三列 TSV。合并全文各窗口的实体并规范化、去重。
2. **关系抽取**使用全文实体表。将 `{{ENTITY_TABLE}}` 替换为按类型、名称排序的两列文本，每行一个实体，类型和完整名称之间用制表符分隔。模板列出完整关系词表，使用时只保留冒号前的来源类型在实体表中出现的行。少于两个实体时跳过此阶段。

样例输入是 Embase 文章 `38457` 的标题和摘要，输出取自 [Qwen3-8B 全量推理结果](../outputs/corpus_kg_extraction/qwen3_8b_v2_ep2_schema1115_vllm/merged_predictions.jsonl) 的同一条记录。原流程将两阶段的三列和六列 TSV 解析、合并为最终 JSON，图谱见 `graph`。
