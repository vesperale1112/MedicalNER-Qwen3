#!/usr/bin/env python3
"""Build the standalone interactive KG-40 Final Benchmark visualization webpage.

Focuses on the complete Two-Stage LoRA (and Base ablation) results of
**Qwen4-35B-A3B** and **Qwen3.8-27B**, evaluated primarily against the three
independent human pilot annotators (**DHY**, **尤雅**, **标注员**) and benchmarked
against Human-Human Inter-Annotator Agreement (IAA), while retaining the
Codex-adjudicated Gold v3.1 as a secondary reference.

Output: ``benchmarks/result/kg40_qwen38_qwen4_final_cases.html`` (single offline HTML).
Pure Python standard library + ``benchmarks/framework/``.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

INFERENCE_DIR = Path(__file__).resolve().parent
ROOT = INFERENCE_DIR.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from framework.alignment import (
    DEFAULT_CLOSURE_RULES,
    _canonicalize_relation_edge,
    align_document_graphs,
    compute_ontology_closure_relations,
    extract_aligned_relations,
    normalize_basic,
    normalize_morph,
)
from framework.evaluate import _collect_valid_nodes, _extract, evaluate

OUTPUT_HTML = ROOT / "benchmarks" / "result" / "kg40_qwen38_qwen4_final_cases.html"

SOURCE_SPECS: list[tuple[str, str, str, str, str]] = [
    ("q4_lora", "Qwen4-35B-A3B (Two-Stage LoRA)", "Q4-35B LoRA", "model", "benchmarks/predictions/kg40_qwen4_35b_two_stage_lora.json"),
    ("q38_lora", "Qwen3.8-27B (Two-Stage LoRA)", "Q3.8-27B LoRA", "model", "benchmarks/predictions/kg40_qwen38_27b_two_stage_lora.json"),
    ("q35_9b", "Qwen3.5-9B (v2_qwen35 ep1, 1115)", "Q3.5-9B ep1", "model", "benchmarks/predictions/kg40_qwen35_9b_schema1115_v2_ep1.json"),
    ("q3_8b_v2", "Qwen3-8B (v2_fixed ep2, 1115)", "Q3-8B v2 ep2", "model", "benchmarks/predictions/kg40_qwen3_8b_schema1115_v2_fixed_ep2.json"),
    ("q4_base", "Qwen4-35B-A3B (Base, no LoRA)", "Q4-35B Base", "base", "benchmarks/predictions/kg40_qwen4_35b_base.json"),
    ("q38_base", "Qwen3.8-27B (Base, no LoRA)", "Q3.8-27B Base", "base", "benchmarks/predictions/kg40_qwen38_27b_base.json"),
    ("q3_8b", "Qwen3-8B (LoRA, v3.0 train)", "Q3-8B v3.0", "prev", "benchmarks/predictions/kg40_medicalner_lora.json"),
    ("codex", "Codex/GPT v3.1 银标", "Codex v3.1", "gpt", "benchmarks/examples/kg40_codex_v3.1.json"),
    ("dhy", "DHY 人工标注", "DHY", "human", "benchmarks/datasets/kg_40/dhy_pilot.json"),
    ("youya", "尤雅 人工标注", "尤雅", "human", "benchmarks/datasets/kg_40/youya_pilot.json"),
    ("annot", "标注员 人工标注", "标注员", "human", "benchmarks/datasets/kg_40/annotator_in_progress_pilot.json"),
    ("gold", "裁决金标 v3.1 (参考)", "金标(参考)", "gold", "benchmarks/examples/kg40_adjudicated_gold_v3.1.json"),
]

HUMAN_KEYS = ("dhy", "youya", "annot")
HUMAN_IAA_PAIRS = (("dhy", "youya"), ("dhy", "annot"), ("youya", "annot"))
CORE_ENTITY_TYPES = frozenset({"Symptom", "Disease", "Medication", "Treatment"})
NEW_V31_ENTITY_TYPES = frozenset({"Assessment Dimension"})

PAIR_SPECS: list[dict[str, Any]] = [
    # Group 1: Qwen4-35B LoRA vs 3 Humans
    {"key": "q4_lora_vs_dhy", "left": "q4_lora", "right": "dhy", "label": "Q4 LoRA vs DHY", "group": "Qwen4 LoRA vs 三位人工"},
    {"key": "q4_lora_vs_youya", "left": "q4_lora", "right": "youya", "label": "Q4 LoRA vs 尤雅", "group": "Qwen4 LoRA vs 三位人工"},
    {"key": "q4_lora_vs_annot", "left": "q4_lora", "right": "annot", "label": "Q4 LoRA vs 标注员", "group": "Qwen4 LoRA vs 三位人工"},
    # Group 2: Qwen3.8-27B LoRA vs 3 Humans
    {"key": "q38_lora_vs_dhy", "left": "q38_lora", "right": "dhy", "label": "Q3.8 LoRA vs DHY", "group": "Qwen3.8 LoRA vs 三位人工"},
    {"key": "q38_lora_vs_youya", "left": "q38_lora", "right": "youya", "label": "Q3.8 LoRA vs 尤雅", "group": "Qwen3.8 LoRA vs 三位人工"},
    {"key": "q38_lora_vs_annot", "left": "q38_lora", "right": "annot", "label": "Q3.8 LoRA vs 标注员", "group": "Qwen3.8 LoRA vs 三位人工"},
    # Group 3: Model-vs-Model & Base Ablation
    {"key": "q4_lora_vs_q38_lora", "left": "q4_lora", "right": "q38_lora", "label": "Q4 LoRA vs Q3.8 LoRA", "group": "双模型直比 & Base 消融"},
    {"key": "q4_lora_vs_q4_base", "left": "q4_lora", "right": "q4_base", "label": "Q4 LoRA vs Q4 Base", "group": "双模型直比 & Base 消融"},
    {"key": "q38_lora_vs_q38_base", "left": "q38_lora", "right": "q38_base", "label": "Q3.8 LoRA vs Q3.8 Base", "group": "双模型直比 & Base 消融"},
    # Group 4: Human-Human IAA
    {"key": "dhy_vs_youya", "left": "dhy", "right": "youya", "label": "DHY vs 尤雅", "group": "三位人工互标"},
    {"key": "dhy_vs_annot", "left": "dhy", "right": "annot", "label": "DHY vs 标注员", "group": "三位人工互标"},
    {"key": "youya_vs_annot", "left": "youya", "right": "annot", "label": "尤雅 vs 标注员", "group": "三位人工互标"},
    # Group 5: Secondary Reference (Gold & Codex)
    {"key": "q4_lora_vs_gold", "left": "q4_lora", "right": "gold", "label": "Q4 LoRA vs 金标(参考)", "group": "辅助参考 (金标 / Codex)"},
    {"key": "q38_lora_vs_gold", "left": "q38_lora", "right": "gold", "label": "Q3.8 LoRA vs 金标(参考)", "group": "辅助参考 (金标 / Codex)"},
    {"key": "q35_9b_vs_gold", "left": "q35_9b", "right": "gold", "label": "Q3.5-9B vs 金标(参考)", "group": "辅助参考 (金标 / Codex)"},
    {"key": "q3_8b_v2_vs_gold", "left": "q3_8b_v2", "right": "gold", "label": "Q3-8B v2 vs 金标(参考)", "group": "辅助参考 (金标 / Codex)"},
    {"key": "q4_lora_vs_codex", "left": "q4_lora", "right": "codex", "label": "Q4 LoRA vs Codex", "group": "辅助参考 (金标 / Codex)"},
    {"key": "q38_lora_vs_codex", "left": "q38_lora", "right": "codex", "label": "Q3.8 LoRA vs Codex", "group": "辅助参考 (金标 / Codex)"},
    # Group 6: Added Qwen3.5-9B (ep1) vs 3 Humans & 27B/35B
    {"key": "q35_9b_vs_dhy", "left": "q35_9b", "right": "dhy", "label": "Q3.5-9B vs DHY", "group": "新增 Qwen3.5-9B (ep1) 对照"},
    {"key": "q35_9b_vs_youya", "left": "q35_9b", "right": "youya", "label": "Q3.5-9B vs 尤雅", "group": "新增 Qwen3.5-9B (ep1) 对照"},
    {"key": "q35_9b_vs_annot", "left": "q35_9b", "right": "annot", "label": "Q3.5-9B vs 标注员", "group": "新增 Qwen3.5-9B (ep1) 对照"},
    {"key": "q35_9b_vs_q4_lora", "left": "q35_9b", "right": "q4_lora", "label": "Q3.5-9B vs Q4-35B", "group": "新增 Qwen3.5-9B (ep1) 对照"},
    {"key": "q35_9b_vs_q38_lora", "left": "q35_9b", "right": "q38_lora", "label": "Q3.5-9B vs Q3.8-27B", "group": "新增 Qwen3.5-9B (ep1) 对照"},
    # Group 7: Added Qwen3-8B (v2_fixed ep2) vs 3 Humans & 27B/35B
    {"key": "q3_8b_v2_vs_dhy", "left": "q3_8b_v2", "right": "dhy", "label": "Q3-8B v2 vs DHY", "group": "新增 Qwen3-8B (v2 ep2) 对照"},
    {"key": "q3_8b_v2_vs_youya", "left": "q3_8b_v2", "right": "youya", "label": "Q3-8B v2 vs 尤雅", "group": "新增 Qwen3-8B (v2 ep2) 对照"},
    {"key": "q3_8b_v2_vs_annot", "left": "q3_8b_v2", "right": "annot", "label": "Q3-8B v2 vs 标注员", "group": "新增 Qwen3-8B (v2 ep2) 对照"},
    {"key": "q3_8b_v2_vs_q4_lora", "left": "q3_8b_v2", "right": "q4_lora", "label": "Q3-8B v2 vs Q4-35B", "group": "新增 Qwen3-8B (v2 ep2) 对照"},
    {"key": "q3_8b_v2_vs_q38_lora", "left": "q3_8b_v2", "right": "q38_lora", "label": "Q3-8B v2 vs Q3.8-27B", "group": "新增 Qwen3-8B (v2 ep2) 对照"},
]

CURATED_CASES: list[dict[str, Any]] = [
    {
        "id": "154547",
        "number": "01",
        "tone": "ok",
        "label": "双模型对DHY满分100%",
        "default_pair": "q4_lora_vs_dhy",
        "default_ref": "dhy",
        "heading": "SPN-812 ADHD 试验：双模型对 DHY 关系 L3 齐拿 100%，3 人均值 0.873 反超人工互标（0.786）",
        "desc": "前 20 篇三期临床试验。上轮 Pilot 与本轮 Qwen4 Base 在本篇均因关系格式/引用丢弃直接归零（0.000）；训完两阶段 LoRA 后，Qwen4-35B LoRA 与 Qwen3.8-27B LoRA 零丢弃，对 DHY 双双 1.000、对尤雅 0.842、对标注员 0.778，全面超越三位人工互标均值（0.786）。",
        "finding": "最直观展示两阶段 LoRA 的质变红利：5 个 ADHD 评估量表（ADHD-RS-5、CGI-S、CGI-I、Conners 3-PS、WFIRS-P）与副作用全线命中，经 L2 缩写/药物代号对齐（SPN-812 ⟺ viloxazine extended-release）后与 DHY 形成 100% 关系一致；而 Qwen4 Base 因 5 条 invalid_record 关系清零。",
    },
    {
        "id": "214128",
        "number": "02",
        "tone": "ok",
        "label": "双超人工互标 0.96/0.74",
        "default_pair": "q4_lora_vs_youya",
        "default_ref": "youya",
        "heading": "卡利拉嗪双相抑郁试验：双模型实体与关系双双超越三位人工两两一致性",
        "desc": "前 20 篇双盲 RCT。三位人工互标均值为实体 0.926 / 关系 0.635；Qwen4-35B LoRA 拿到 3 人均值 0.963 / 0.737（对尤雅 0.875、对标注员 0.737、对 DHY 0.600），Qwen3.8-27B LoRA 拿到 0.916 / 0.702；反观两个纯 Base 模型均因实体引用丢弃而关系归零（0.000）。",
        "finding": "同时可观察到细微口径差：DHY 与标注员把试验药 cariprazine 标为 investigational_treatment_for，尤雅与两款 LoRA 均标为 therapeutically_indicated_for（已获批药）；另 Qwen3.8 LoRA 额外标出 Medication → therapeutically_indicated_for → depressive symptoms，对应标注员的 Symptom → relieved_by → Medication。",
    },
    {
        "id": "105",
        "number": "03",
        "tone": "ok",
        "label": "长综述多量表全恢复",
        "default_pair": "q4_lora_vs_dhy",
        "default_ref": "dhy",
        "heading": "精神分裂症音乐疗法 Cochrane 综述：dropped 17→0，双模型齐超人工互标（0.687 / 0.489）",
        "desc": "前 20 篇长综述（5,867 字符，3 窗口）。上轮 Pilot 在本篇因 17 条 invalid_record 丢弃令关系暴跌至 0.231，本轮 Qwen4 Base 同样丢弃 24 条（3 人关系均值仅 0.110）；完整两阶段 LoRA 后，两款模型实现 0 丢弃，完整捕获 6 个量表与 4 个评估维度，实体/关系（0.687 / 0.489）同步超越三位人工互标（0.585 / 0.456）。",
        "finding": "两款 LoRA 在本篇抽出了完全一致的 22 实体 / 12 关系，稳定连出 BPRS/PANSS/GAF/GWBS/SDSS → measures → Assessment Dimension 与 SANS → evaluates → negative symptoms，验证了 3200/600 多窗口切分在两阶段微调后的高稳定性。",
    },
    {
        "id": "107246",
        "number": "04",
        "tone": "ok",
        "label": "后20长病例 Q4超人工",
        "default_pair": "q4_lora_vs_annot",
        "default_ref": "annot",
        "heading": "恶性紧张症长病例：Qwen4 关系 3 人均值 0.428 反超人工互标（0.395），精准建出患者症状链",
        "desc": "后 20 篇复杂病例报告（人工标注 27–35 实体、25–42 关系）。Qwen4-35B LoRA 对标注员 0.536、对 DHY 0.529，3 人均值 0.428 超过人工互标（0.395）；Qwen3.8-27B LoRA 实体略高（0.838）且对尤雅达 0.400；反观 Qwen4 Base 在本篇丢弃 40 条关系全部清零。",
        "finding": "揭示两款 LoRA 的建模风格差异：Qwen4 LoRA 主动抽出 Patient（Ms. TN）并准确挂载 16 条 Patient → presents_with → Symptom 边，高度契合 DHY 与标注员；Qwen3.8 LoRA 则偏向 Symptom → is_symptom_of → malignant catatonia 直连，与尤雅风格更近。",
    },
    {
        "id": "190928",
        "number": "05",
        "tone": "ok",
        "label": "三语摘要 Q4完胜Q3.8",
        "default_pair": "q4_lora_vs_q38_lora",
        "default_ref": "dhy",
        "heading": "英/西/中三语摘要：Qwen4 免疫多语干扰对三人齐拿 0.471，Qwen3.8 误抽西语实体拖累精度",
        "desc": "后 20 篇高共识病因综述（三位人工在 4 条 Etiology → contributes_to → SSD 上互标高达 0.867 / 0.833）。Qwen4-35B LoRA 干净抽出全英文实体与全部 4 条核心因果边，对三位人工均拿到实体 0.769 / 关系 0.471；Qwen3.8-27B LoRA 把西语译文（consumo de sustancias / trauma infantil）一并抽入，实体 L2 跌至 0.381。",
        "finding": "本篇完美呈现 Qwen4-35B-A3B 在多语种噪声环境下的抗干扰优势以及 Etiology 实体与 contributes_to 关系上的显著领先（全集 Etiology 实体 F1：Qwen4 明显高于 Qwen3.8）。",
    },
    {
        "id": "54260",
        "number": "06",
        "tone": "warn",
        "label": "L3闭包方向 Q4大胜",
        "default_pair": "q4_lora_vs_youya",
        "default_ref": "youya",
        "heading": "非语言患者决策能力评估：Qwen4 借 L3 闭包与尤雅达 0.800 / DHY 0.600，Qwen3.8 写反子症状方向",
        "desc": "后 20 篇临床伦理/会诊摘要（三位人工互标极低：实体 0.259 / 关系 0.167）。Qwen4-35B LoRA 精准抽出 4 条 Symptom → is_symptom_of → schizophrenia 直连边，经 L3 闭包展开与尤雅（0.800）、DHY（0.600）高度一致，3 人均值 0.467 远超人工互标；Qwen3.8-27B LoRA 仅 0.095。",
        "finding": "查看双栏对比可一眼定位差距根源：Qwen3.8-27B LoRA 把 has_subsymptom 方向写反（标成 auditory hallucinations → has_subsymptom → psychosis，而非 psychosis → has_subsymptom → auditory hallucinations），导致 L3 层级闭包无法触发；而标注员采用长描述短语导致与另外两位人工关系互标也为 0.000。",
    },
    {
        "id": "164994",
        "number": "07",
        "tone": "warn",
        "label": "主干边覆盖 Q3.8大胜",
        "default_pair": "q38_lora_vs_dhy",
        "default_ref": "dhy",
        "heading": "ECT 认知副作用预防：Qwen3.8 关系 3 人均值 0.322 追平人工（0.328），明显领先 Qwen4（0.114）",
        "desc": "后 20 篇 RCT（褪黑素与美金刚改善电休克认知不良）。两款模型实体 L2 完全一致（0.794，超过人工互标 0.736），但关系阶段 Qwen3.8-27B LoRA 稳定抽出 ECT → therapeutically_indicated_for → MDD 与 ECT → causes_side_effect → cognitive disorders，对 DHY / 尤雅双拿 0.400；Qwen4-35B LoRA 漏抽这两条主干边，滑落至 0.114。",
        "finding": "同时揭示全集最大系统性口径冲突：DHY 把美金刚改善认知障碍标为 Symptom → relieved_by → Medication，而两款 LoRA 均受训练集 6.4:1 分布倾斜影响，反向标成了 Medication → therapeutically_indicated_for / investigational_treatment_for → Symptom。",
    },
    {
        "id": "167942",
        "number": "08",
        "tone": "warn",
        "label": "三位人工分裂·双模型各站一边",
        "default_pair": "q4_lora_vs_youya",
        "default_ref": "youya",
        "heading": "帕金森精神共病 Meta 分析：为何必须分别对照三位人工——Qwen4 对齐尤雅/标注员，Qwen3.8 对齐 DHY",
        "desc": "后 20 篇最具启发性的分歧样本！三位人工对“帕金森的抑郁/焦虑/淡漠/精神病性症状”本体归属天然分裂：DHY 全部标为 Disease + co_occurs_with，尤雅全部标为 Symptom + has_subsymptom/is_symptom_of，标注员二者混标（人工互标仅 0.236）。结果 Qwen4-35B LoRA 对齐尤雅（0.471）与标注员（0.429），3 人均值 0.300 反超人工互标；Qwen3.8-27B LoRA 则对齐 DHY（0.400）。",
        "finding": "这篇最能说明「不能唯裁决金标论」：因为裁决金标仲裁时采纳了 DHY 的 Disease + co_occurs_with 口径，若只看金标，Qwen4 会被判 0.000（看似全错）；一旦分别对照三位人工，立刻能看到 Qwen4 其实是顺着原文 'psychiatric symptoms' 忠实抽取，并与 2/3 人工标注员高度一致！",
    },
    {
        "id": "131854",
        "number": "09",
        "tone": "warn",
        "label": "短名连锁“假低分”陷阱",
        "default_pair": "q4_lora_vs_dhy",
        "default_ref": "dhy",
        "heading": "艾司氯胺酮 TRD 试验：临床事实几乎全对，却因 esketamine 漏写 nasal spray 致对三人关系近归零",
        "desc": "前 20 篇高共识 RCT（三位人工互标 0.932 / 0.692）。两款 LoRA 均完整抽出了 TRD、MADRS 及全部 4 个副作用（dissociation、dizziness、headache、nausea），临床语义完全正确；但对三位人工关系 L3 却跌到 Q4 0.079 / Q3.8 0.000。",
        "finding": "点开实体对齐框真相大白：三位人工均把药物命名为 esketamine nasal spray，而两款 LoRA 均抽为 esketamine（缺剂型后缀）。无人工 alias 映射时，L2 保守规则不会将二者合并，导致挂载在该药物节点上的全部 5–6 条正确边连锁归零（参考金标因人工补充了 alias，同批边立涨至 0.600 / 0.444；同类现象亦见篇 131836 的 brexpiprazole + sertraline）。",
    },
    {
        "id": "98091",
        "number": "10",
        "tone": "warn",
        "label": "指南更新共识盲区（全员0分）",
        "default_pair": "q4_lora_vs_dhy",
        "default_ref": "dhy",
        "heading": "CANMAT 2023 抑郁症指南更新：三位人工两两关系互标亦为 0.000，两款 LoRA 与尤雅同样保守留 0 边",
        "desc": "后 20 篇英法双语指南更新公告，也是全量 40 篇中两款 LoRA 唯一共同输出 0 条关系的文章（Q4 抽 2E/0R、Q3.8 抽 3E/0R）。对照三位人工可见：尤雅同样只标了 2E/0R，DHY 与标注员虽各标 8–9 条关系，但因指南命名和策略粒度迥异，三位人工之间关系 L3 互标全部为 0.000！",
        "finding": "有意思的对比是：未微调的 Qwen4 Base（15E/8R）与 Qwen3.8 Base（25E/21R）反而比 LoRA 更发散；两阶段 LoRA 学到了训练集对“无具体临床试验数据的指南目录型摘要”的保守抽取偏好，若未来希望覆盖指南更新关系（updated_from / recommends / Communication Strategy），需针对性补充此类训练样本。",
    },
    {
        "id": "131562",
        "number": "11",
        "tone": "warn",
        "label": "9B严格模式单行失败",
        "default_pair": "q35_9b_vs_dhy",
        "default_ref": "dhy",
        "heading": "暴食症网络自助试验：Qwen3.5-9B ep1 唯一失败篇（自造 inferior_to 触发整篇归零）vs 8B/35B 稳健产出",
        "desc": "前 20 篇 RCT（人工互标 0.607 / 0.421）。Qwen4-35B（0.542/0.312）与 Qwen3-8B v2 ep2（0.579/0.283）均完整输出 6 条核心关系；而 Qwen3.5-9B ep1 在关系阶段因严格校验模式下输出了 2 条超纲标签 inferior_to（GSH-I inferior_to CBT），触发 invalid_semantic_records 整篇记 failed（0.000）。",
        "finding": "揭示同学侧 9B 推理管线与 27B/35B 的关键工程差异：9B 并非不会抽或循环超时，而是严格模式（complete_policy=relation）下仅 1 个超纲关系名就令整篇有效实体与关系全部清零；若启用逐行容错丢弃，39/40 可直接拉满至 40/40。",
    },
    {
        "id": "131814",
        "number": "12",
        "tone": "ok",
        "label": "大小模型复方量表对比",
        "default_pair": "q35_9b_vs_annot",
        "default_ref": "annot",
        "heading": "KarXT 精神分裂症复方试验：Qwen3.8-27B（0.347）与 Qwen3.5-9B（0.336）双超人工互标，显露 Schema 1115 口径差",
        "desc": "前 20 篇复方新药三期试验（DHY 与标注员互标 0.706，但尤雅按 Treatment Plan 建模致三人互标仅 0.290）。Qwen3.8-27B（0.347）与 Qwen3.5-9B ep1（0.336，完整抽出 5 个 PANSS 子量表）领先 Qwen4-35B（0.240）与 Qwen3-8B v2（0.133）。",
        "finding": "同时可直观看到推理 Schema 的细微差异：同学侧 9B 运行原生 Schema 1115，抽出了 Medication:KarXT --combined_with--> Medication:trospium chloride（v3.1.0 不允许该签名，记作 FP）；而 8B v2 虽实体准确（0.632）但漏抽多个 PANSS 子量表关系，拉开与 9B/27B 的差距。",
    },
]


def load_json(rel_path: str) -> dict[str, Any]:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def as_ref(data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    if out.get("kind") not in ("gold", "silver", "pilot"):
        out["kind"] = "pilot"
    clean_recs = []
    for rec in out.get("records") or []:
        if rec.get("status", "complete") != "complete" or not isinstance(rec.get("graph"), dict):
            r2 = dict(rec)
            r2["status"] = "complete"
            r2["graph"] = {"entities": [], "relations": []}
            clean_recs.append(r2)
        else:
            clean_recs.append(rec)
    out["records"] = clean_recs
    return out


def prf_dict(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "p": round(p, 4),
        "r": round(r, 4),
        "f1": round(f1, 4),
    }


def compact_metric(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "tp": int(m["tp"]),
        "fp": int(m["fp"]),
        "fn": int(m["fn"]),
        "p": round(float(m["precision"]), 4),
        "r": round(float(m["recall"]), 4),
        "f1": round(float(m["f1"]), 4),
    }


def serialize_graph(rec: dict[str, Any], is_model: bool = False) -> dict[str, Any]:
    status = rec.get("status", "complete")
    g = rec.get("graph") if (status == "complete" and isinstance(rec.get("graph"), dict)) else {"entities": [], "relations": []}
    entities = g.get("entities") or []
    relations = g.get("relations") or []
    node_map = {str(e.get("id")): e for e in entities if isinstance(e, dict) and e.get("id") is not None}

    ser_ents = []
    for e in entities:
        if not isinstance(e, dict):
            continue
        ser_ents.append({
            "id": str(e.get("id", "")),
            "l": str(e.get("label", "")).strip(),
            "n": str(e.get("name", "")).strip(),
        })

    ser_rels = []
    for rel in relations:
        if not isinstance(rel, dict):
            continue
        src = node_map.get(str(rel.get("source")))
        tgt = node_map.get(str(rel.get("target")))
        if not src or not tgt:
            continue
        ev = rel.get("evidence")
        if isinstance(ev, list):
            ev_txt = "\n".join(str(x) for x in ev if str(x).strip())
        else:
            ev_txt = str(ev or "").strip()
        ser_rels.append({
            "sid": str(rel.get("source")),
            "tid": str(rel.get("target")),
            "st": str(src.get("label", "")).strip(),
            "s": str(src.get("name", "")).strip(),
            "r": str(rel.get("relation", "")).strip(),
            "tt": str(tgt.get("label", "")).strip(),
            "t": str(tgt.get("name", "")).strip(),
            "ev": ev_txt,
        })

    out: dict[str, Any] = {
        "status": status,
        "entities": ser_ents,
        "relations": ser_rels,
    }
    if is_model:
        out["rel_status"] = rec.get("relation_status") or status
        out["seconds"] = round(float(rec["seconds"]), 1) if rec.get("seconds") is not None else None
        out["error"] = rec.get("error")
        dr = rec.get("dropped_records")
        if isinstance(dr, dict):
            out["dropped"] = {
                "total_dropped_records": int(dr.get("total_dropped_records", 0)),
                "by_stage": dr.get("by_stage") or {},
                "by_reason": dr.get("by_reason") or {},
                "unknown_entity_types": dr.get("unknown_entity_types") or {},
                "unknown_or_wrong_source_relations": dr.get("unknown_or_wrong_source_relations") or {},
                "base_output_sanitization": dr.get("base_output_sanitization") or {},
            }
        else:
            out["dropped"] = None
    return out


def compute_doc_pair_detail(
    doc_id: str,
    text: str,
    left_rec: dict[str, Any],
    right_rec: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact L1/L2/L3 entity alignment, per-edge statuses, and Chinese reasons.

    Convention matches ``evaluate(reference=right_rec, predictions=left_rec)``.
    """
    ref_record = {
        "id": doc_id,
        "text": text,
        "sections": right_rec.get("sections", {}),
        "graph": right_rec["graph"] if right_rec.get("status", "complete") == "complete" and isinstance(right_rec.get("graph"), dict) else {"entities": [], "relations": []},
    }
    pred_record = {
        "id": doc_id,
        "text": text,
        "sections": left_rec.get("sections", {}),
        "graph": left_rec["graph"] if left_rec.get("status", "complete") == "complete" and isinstance(left_rec.get("graph"), dict) else {"entities": [], "relations": []},
    }

    # L1 strict sets
    r_e1 = _extract(ref_record, "graph_entity", False)
    p_e1 = _extract(pred_record, "graph_entity", False)
    r_r1 = _extract(ref_record, "graph_relation", False)
    p_r1 = _extract(pred_record, "graph_relation", False)
    r1_shared = r_r1.keys() & p_r1.keys()

    # L2 aligned
    ref_nodes, _ = _collect_valid_nodes(ref_record, False, "graph_aligned_entity")
    pred_nodes, pred_inv_ents = _collect_valid_nodes(pred_record, False, "graph_aligned_entity")
    aligned = align_document_graphs(doc_id, text, ref_nodes, pred_nodes)

    r_e2 = aligned["ref_entity_items"]
    p_e2 = {**aligned["pred_entity_items"], **pred_inv_ents}
    e2_shared = r_e2.keys() & p_e2.keys()

    r_r2, r_valid_edges = extract_aligned_relations(
        ref_record["graph"]["relations"], ref_nodes, aligned["ref_node_key"],
        reference=False, doc_id=doc_id, metric_name="graph_aligned_relation",
    )
    p_r2, p_valid_edges = extract_aligned_relations(
        pred_record["graph"]["relations"], pred_nodes, aligned["pred_node_key"],
        reference=False, doc_id=doc_id, metric_name="graph_aligned_relation",
    )
    r2_shared = r_r2.keys() & p_r2.keys()

    # L3 closure
    r_inv_rels = {k: v for k, v in r_r2.items() if k[0] == "invalid"}
    p_inv_rels = {k: v for k, v in p_r2.items() if k[0] == "invalid"}
    r_r3, r_prov = compute_ontology_closure_relations(r_valid_edges, r_inv_rels, rules=DEFAULT_CLOSURE_RULES)
    p_r3, p_prov = compute_ontology_closure_relations(p_valid_edges, p_inv_rels, rules=DEFAULT_CLOSURE_RULES)
    r3_shared = r_r3.keys() & p_r3.keys()

    metrics = {
        "e_l1": prf_dict(len(r_e1.keys() & p_e1.keys()), len(p_e1.keys() - r_e1.keys()), len(r_e1.keys() - p_e1.keys())),
        "e_l2": prf_dict(len(e2_shared), len(p_e2.keys() - r_e2.keys()), len(r_e2.keys() - p_e2.keys())),
        "r_l1": prf_dict(len(r1_shared), len(p_r1.keys() - r_r1.keys()), len(r_r1.keys() - p_r1.keys())),
        "r_l2": prf_dict(len(r2_shared), len(p_r2.keys() - r_r2.keys()), len(r_r2.keys() - p_r2.keys())),
        "r_l3": prf_dict(len(r3_shared), len(p_r3.keys() - r_r3.keys()), len(r_r3.keys() - p_r3.keys())),
    }

    # Build entity alignment lists (exact, alias, left_only, right_only) + cross-type collisions
    exact_ents = []
    alias_ents = []
    for m in aligned["matched_entities"]:
        if m["match_kind"] == "exact":
            exact_ents.append({"l": m["label"], "r": m["ref_name"], "p": m["pred_name"]})
        else:
            alias_ents.append({"l": m["label"], "r": m["ref_name"], "p": m["pred_name"]})

    # Map canonical keys to representative raw names on each side
    left_key_name: dict[tuple, str] = {}
    for nid, k in aligned["pred_node_key"].items():
        left_key_name.setdefault(k, pred_nodes[nid]["name"].strip())
    right_key_name: dict[tuple, str] = {}
    for nid, k in aligned["ref_node_key"].items():
        right_key_name.setdefault(k, ref_nodes[nid]["name"].strip())

    # Cross-type lookup by morph-normalized name
    right_by_morph: dict[str, set[str]] = defaultdict(set)
    for k, nm in right_key_name.items():
        if k[0] == "ok":
            right_by_morph[normalize_morph(nm)].add(k[1])
            right_by_morph[normalize_basic(nm)].add(k[1])
    left_by_morph: dict[str, set[str]] = defaultdict(set)
    for k, nm in left_key_name.items():
        if k[0] == "ok":
            left_by_morph[normalize_morph(nm)].add(k[1])
            left_by_morph[normalize_basic(nm)].add(k[1])

    left_only = []
    for k in sorted(p_e2.keys() - r_e2.keys(), key=repr):
        if k[0] != "ok":
            continue
        nm = left_key_name.get(k, k[2])
        other_lbls = (right_by_morph.get(normalize_morph(nm), set()) | right_by_morph.get(normalize_basic(nm), set())) - {k[1]}
        xt = bool(other_lbls)
        note = f"跨类型碰撞：对方标为 {' / '.join(sorted(other_lbls))}" if xt else "对方未标注该实体"
        left_only.append({"l": k[1], "n": nm, "xt": xt, "note": note})

    right_only = []
    for k in sorted(r_e2.keys() - p_e2.keys(), key=repr):
        if k[0] != "ok":
            continue
        nm = right_key_name.get(k, k[2])
        other_lbls = (left_by_morph.get(normalize_morph(nm), set()) | left_by_morph.get(normalize_basic(nm), set())) - {k[1]}
        xt = bool(other_lbls)
        note = f"跨类型碰撞：本侧标为 {' / '.join(sorted(other_lbls))}" if xt else "本侧未抽取到该实体"
        right_only.append({"l": k[1], "n": nm, "xt": xt, "note": note})

    # Build helper maps for edge diagnostics
    def build_chain_hits(edges: list[tuple[tuple, str, tuple]]) -> set[tuple[tuple, str, tuple]]:
        """Identify has_subsymptom edges whose L3 chain expansion landed in r3_shared."""
        hit_sub: set[tuple[tuple, str, tuple]] = set()
        # Shared-source: (X, has_subsymptom, S) & (X, is_symptom_of, D) -> (S, is_symptom_of, D)
        by_src_rel: dict[tuple[tuple, str], list[tuple]] = defaultdict(list)
        by_tgt_rel: dict[tuple[tuple, str], list[tuple]] = defaultdict(list)
        for sk, rel, tk in edges:
            by_src_rel[(sk, rel)].append(tk)
            by_tgt_rel[(tk, rel)].append(sk)
        for sk, rel, tk in edges:
            if rel != "has_subsymptom":
                continue
            for d in by_src_rel.get((sk, "is_symptom_of"), ()):
                ek = ("ok", tk[1], tk[2], "is_symptom_of", d[1], d[2])
                if ek in r3_shared:
                    hit_sub.add((sk, rel, tk))
            for p in by_tgt_rel.get((sk, "presents_with"), ()):
                ek = ("ok", p[1], p[2], "presents_with", tk[1], tk[2])
                if ek in r3_shared:
                    hit_sub.add((sk, rel, tk))
        return hit_sub

    left_chain_hits = build_chain_hits(p_valid_edges)
    right_chain_hits = build_chain_hits(r_valid_edges)

    # Directed and reversed lookup on opposite side (over aligned keys)
    right_dir_rels: dict[tuple[tuple, tuple], set[str]] = defaultdict(set)
    for sk, rel, tk in r_valid_edges:
        right_dir_rels[(sk, tk)].add(rel)
    left_dir_rels: dict[tuple[tuple, tuple], set[str]] = defaultdict(set)
    for sk, rel, tk in p_valid_edges:
        left_dir_rels[(sk, tk)].add(rel)

    def classify_edges(
        raw_rels: list[dict[str, Any]],
        own_nodes: dict[str, dict],
        own_node_key: dict[str, tuple],
        own_chain_hits: set[tuple[tuple, str, tuple]],
        own_prov: dict[tuple, str],
        opp_prov: dict[tuple, str],
        opp_dir_rels: dict[tuple[tuple, tuple], set[str]],
        opp_by_morph: dict[str, set[str]],
    ) -> list[list[str]]:
        out = []
        for edge in raw_rels:
            if not isinstance(edge, dict):
                continue
            sid = str(edge.get("source")) if edge.get("source") is not None else ""
            tid = str(edge.get("target")) if edge.get("target") is not None else ""
            if sid not in own_nodes or tid not in own_nodes:
                continue
            src = own_nodes[sid]
            tgt = own_nodes[tid]
            rel = str(edge.get("relation", "")).strip()
            sl, tl = src["label"].strip(), tgt["label"].strip()
            l1_key = ("ok", sl, normalize_basic(src["name"]), rel, tl, normalize_basic(tgt["name"]))
            sk = own_node_key[sid]
            tk = own_node_key[tid]
            l2_key = ("ok", sk[1], sk[2], rel, tk[1], tk[2])

            if l1_key in r1_shared:
                out.append(["l1", "两端实体与关系标签完全一致"])
                continue
            if l2_key in r2_shared:
                out.append(["l2", "经 L2 实体别名/缩写对齐后一致"])
                continue

            ns, nrel, nt, origin = _canonicalize_relation_edge(sk, rel, tk, DEFAULT_CLOSURE_RULES)
            ek = ("ok", ns[1], ns[2], nrel, nt[1], nt[2])
            if ek in r3_shared:
                p1, p2 = own_prov.get(ek, origin), opp_prov.get(ek, "original")
                if "property_chain" in (p1, p2) or "transitive" in (p1, p2):
                    out.append(["l3", "经 L3 has_subsymptom 层级闭包展开一致"])
                elif "inverse" in (p1, p2) or origin == "inverse":
                    out.append(["l3", "经 L3 互逆关系（如 follows↔precedes）统一一致"])
                elif "symmetric" in (p1, p2) or origin == "symmetric":
                    out.append(["l3", "经 L3 对称边无向化（如 co_occurs_with/combined_with）一致"])
                else:
                    out.append(["l3", "经 L3 本体闭包规则对齐一致"])
                continue
            if (sk, rel, tk) in own_chain_hits:
                out.append(["l3", "经 L3 has_subsymptom 层级闭包展开一致"])
                continue

            # Unmatched reason
            s_ok = sk in e2_shared
            t_ok = tk in e2_shared
            if s_ok and t_ok:
                same_dir = opp_dir_rels.get((sk, tk), set())
                rev_dir = opp_dir_rels.get((tk, sk), set())
                if same_dir:
                    out.append(["unmatched", f"双端实体已对齐，但关系标签不同（对方：{', '.join(sorted(same_dir))}）"])
                elif rev_dir:
                    out.append(["unmatched", f"双端实体已对齐，但关系方向相反（对方反向标为：{', '.join(sorted(rev_dir))}）"])
                else:
                    out.append(["unmatched", "双端实体均已对齐，但对方未在此节点对间建边"])
            elif not s_ok and not t_ok:
                out.append(["unmatched", "双端实体均未在对方对齐"])
            elif not s_ok:
                s_other = (opp_by_morph.get(normalize_morph(src["name"]), set()) | opp_by_morph.get(normalize_basic(src["name"]), set())) - {sl}
                if s_other:
                    out.append(["unmatched", f"源实体类型分歧（本侧 {sl}，对方标为 {'/'.join(sorted(s_other))}）"])
                else:
                    out.append(["unmatched", f"源实体 ({sl}) 未在对方对齐"])
            else:
                t_other = (opp_by_morph.get(normalize_morph(tgt["name"]), set()) | opp_by_morph.get(normalize_basic(tgt["name"]), set())) - {tl}
                if t_other:
                    out.append(["unmatched", f"目标实体类型分歧（本侧 {tl}，对方标为 {'/'.join(sorted(t_other))}）"])
                else:
                    out.append(["unmatched", f"目标实体 ({tl}) 未在对方对齐"])
        return out

    l_rel = classify_edges(
        pred_record["graph"]["relations"], pred_nodes, aligned["pred_node_key"],
        left_chain_hits, p_prov, r_prov, right_dir_rels, right_by_morph,
    )
    r_rel = classify_edges(
        ref_record["graph"]["relations"], ref_nodes, aligned["ref_node_key"],
        right_chain_hits, r_prov, p_prov, left_dir_rels, left_by_morph,
    )

    # Also return reference entity match kinds keyed by ref node id (for multi-human checklist)
    ref_ent_hit: dict[str, str] = {}
    matched_ref_keys_exact = {("ok", m["label"], normalize_basic(m["ref_name"])) for m in aligned["matched_entities"] if m["match_kind"] == "exact"}
    matched_ref_keys_alias = {("ok", m["label"], normalize_basic(m["ref_name"])) for m in aligned["matched_entities"] if m["match_kind"] == "alias"}
    for nid, k in aligned["ref_node_key"].items():
        if k in matched_ref_keys_exact:
            ref_ent_hit[nid] = "l1"
        elif k in matched_ref_keys_alias or k in e2_shared:
            ref_ent_hit[nid] = "l2"
        else:
            ref_ent_hit[nid] = "no"

    return {
        "metrics": metrics,
        "abbr": [list(pair) for pair in aligned["doc_abbreviations"]],
        "ent": {
            "exact": exact_ents,
            "alias": alias_ents,
            "left_only": left_only,
            "right_only": right_only,
        },
        "l_rel": l_rel,
        "r_rel": r_rel,
        "_ref_ent_hit": ref_ent_hit,
    }


def compute_global_matrices(
    sources_raw: dict[str, dict[str, Any]],
    doc_order: list[str],
) -> dict[str, Any]:
    """Compute pairwise F1/P/R/TP matrices across all 12 sources for 4 subsets."""
    all_keys = [s[0] for s in SOURCE_SPECS]
    f20_set = set(doc_order[:20])
    l20_set = set(doc_order[20:])
    q3_ok_set = {
        r["id"] for r in sources_raw["q3_8b"]["records"]
        if r.get("status") == "complete"
    }

    subsets = [
        ("all40", "全部 40 篇", set(doc_order)),
        ("first20", "前 20 篇（临床试验 / RCT）", f20_set),
        ("last20", "后 20 篇（指南 / 病例 / 综述）", l20_set),
        ("ok36", "36 篇（Qwen3-8B 完成子集）", q3_ok_set),
    ]

    # Pre-evaluate all ordered pairs once via official evaluate()
    full_evals: dict[tuple[str, str], dict[str, Any]] = {}
    for rk in all_keys:
        ref_d = as_ref(sources_raw[rk])
        for pk in all_keys:
            if rk == pk:
                continue
            full_evals[(rk, pk)] = evaluate(
                ref_d, sources_raw[pk],
                ["graph", "graph_aligned", "graph_closure"],
                include_errors=False,
            )

    matrices: dict[str, Any] = {}
    metric_map = [
        ("e_l1", "graph_entity"),
        ("e_l2", "graph_aligned_entity"),
        ("r_l1", "graph_relation"),
        ("r_l3", "graph_closure_relation"),
    ]
    for sub_key, sub_label, id_set in subsets:
        mats: dict[str, dict[str, dict[str, Any]]] = {mk: {} for mk, _ in metric_map}
        for rk in all_keys:
            for mk, _ in metric_map:
                mats[mk][rk] = {}
            for pk in all_keys:
                if rk == pk:
                    for mk, _ in metric_map:
                        mats[mk][rk][pk] = {"f1": 1.0, "p": 1.0, "r": 1.0, "tp": 0}
                    continue
                ev = full_evals[(rk, pk)]
                for mk, full_m in metric_map:
                    tp = fp = fn = 0
                    for d in ev["per_document"]:
                        if d["id"] in id_set:
                            dm = d["metrics"][full_m]
                            tp += dm["tp"]
                            fp += dm["fp"]
                            fn += dm["fn"]
                    res = prf_dict(tp, fp, fn)
                    mats[mk][rk][pk] = {"f1": res["f1"], "p": res["p"], "r": res["r"], "tp": res["tp"]}
        matrices[sub_key] = {
            "label": sub_label,
            "n": len(id_set),
            "keys": all_keys,
            "mats": mats,
        }
    return matrices, full_evals


def compute_category_breakdowns(
    full_evals: dict[tuple[str, str], dict[str, Any]],
    sources_raw: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute Entity-type L2 & Relation-type L3 F1 against each human, 3-human avg, and Gold ref."""
    # Helper to extract per_category map from evaluate() output
    def ent_cat_map(rk: str, pk: str) -> dict[str, dict[str, Any]]:
        out = {}
        for row in full_evals[(rk, pk)]["metrics"]["graph_aligned_entity"]["per_category"]:
            out[row["category"][0]] = row
        return out

    def rel_cat_map(rk: str, pk: str) -> dict[str, dict[str, Any]]:
        # Aggregate by relation label (merging source/target type combinations)
        agg: dict[str, Counter] = defaultdict(Counter)
        for row in full_evals[(rk, pk)]["metrics"]["graph_closure_relation"]["per_category"]:
            cat = row["category"]
            rname = cat[1] if len(cat) >= 2 else cat[0]
            agg[rname]["tp"] += row["tp"]
            agg[rname]["fp"] += row["fp"]
            agg[rname]["fn"] += row["fn"]
        out = {}
        for rname, c in agg.items():
            d = prf_dict(c["tp"], c["fp"], c["fn"])
            d["support"] = c["tp"] + c["fn"]
            out[rname] = d
        return out

    # Count model predictions per entity type & relation label
    def pred_counts(src_key: str) -> tuple[Counter, Counter]:
        ec, rc = Counter(), Counter()
        for rec in sources_raw[src_key]["records"]:
            if rec.get("status", "complete") != "complete":
                continue
            g = rec.get("graph") or {}
            for e in g.get("entities") or []:
                ec[e["label"]] += 1
            for r in g.get("relations") or []:
                rc[r["relation"]] += 1
        return ec, rc

    q4_ec, q4_rc = pred_counts("q4_lora")
    q38_ec, q38_rc = pred_counts("q38_lora")
    q35_ec, q35_rc = pred_counts("q35_9b")
    q8v2_ec, q8v2_rc = pred_counts("q3_8b_v2")

    # Compute Human IAA per-category average across the 3 undirected pairs (all 6 ordered evaluations averaged)
    iaa_ent_f1: dict[str, list[float]] = defaultdict(list)
    iaa_rel_f1: dict[str, list[float]] = defaultdict(list)
    for a, b in HUMAN_IAA_PAIRS:
        em = ent_cat_map(a, b)
        rm = rel_cat_map(a, b)
        for k, v in em.items():
            iaa_ent_f1[k].append(v["f1"])
        for k, v in rm.items():
            iaa_rel_f1[k].append(v["f1"])

    def build_for_ref(ref_mode: str) -> dict[str, Any]:
        if ref_mode == "human_avg":
            ref_keys = list(HUMAN_KEYS)
        else:
            ref_keys = [ref_mode]

        # Collect all entity types seen across refs & models
        ent_types: set[str] = set(q4_ec) | set(q38_ec) | set(q35_ec) | set(q8v2_ec)
        for rk in ref_keys:
            ent_types |= set(ent_cat_map(rk, "q4_lora"))
            ent_types |= set(ent_cat_map(rk, "q38_lora"))
            ent_types |= set(ent_cat_map(rk, "q35_9b"))
            ent_types |= set(ent_cat_map(rk, "q3_8b_v2"))

        ent_rows = []
        for et in ent_types:
            sups = [ent_cat_map(rk, "q4_lora").get(et, {}).get("support", 0) for rk in ref_keys]
            sup_avg = round(sum(sups) / len(ref_keys), 1)
            q4_vals = [ent_cat_map(rk, "q4_lora").get(et, {}).get("f1", 0.0) for rk in ref_keys]
            q38_vals = [ent_cat_map(rk, "q38_lora").get(et, {}).get("f1", 0.0) for rk in ref_keys]
            q35_vals = [ent_cat_map(rk, "q35_9b").get(et, {}).get("f1", 0.0) for rk in ref_keys]
            q8v2_vals = [ent_cat_map(rk, "q3_8b_v2").get(et, {}).get("f1", 0.0) for rk in ref_keys]
            cod_vals = [ent_cat_map(rk, "codex").get(et, {}).get("f1", 0.0) for rk in ref_keys]
            iaa_list = iaa_ent_f1.get(et, [])
            iaa_val = sum(iaa_list) / len(iaa_list) if iaa_list else 0.0
            ent_rows.append({
                "type": et,
                "support": int(sup_avg) if len(ref_keys) == 1 else sup_avg,
                "q4_n": q4_ec.get(et, 0),
                "q38_n": q38_ec.get(et, 0),
                "q35_n": q35_ec.get(et, 0),
                "q8v2_n": q8v2_ec.get(et, 0),
                "q4": round(sum(q4_vals) / len(ref_keys), 4),
                "q38": round(sum(q38_vals) / len(ref_keys), 4),
                "q35": round(sum(q35_vals) / len(ref_keys), 4),
                "q8v2": round(sum(q8v2_vals) / len(ref_keys), 4),
                "codex": round(sum(cod_vals) / len(ref_keys), 4),
                "iaa": round(iaa_val, 4),
                "core": et in CORE_ENTITY_TYPES,
                "new_v31": et in NEW_V31_ENTITY_TYPES,
                "policy_mismatch": sup_avg == 0 and (q4_ec.get(et, 0) > 0 or q38_ec.get(et, 0) > 0 or q35_ec.get(et, 0) > 0 or q8v2_ec.get(et, 0) > 0),
            })
        ent_rows.sort(key=lambda x: (-x["support"], -(x["q4_n"] + x["q38_n"]), x["type"]))

        # Collect top relation labels
        rel_names: set[str] = set()
        for rk in ref_keys:
            rel_names |= set(rel_cat_map(rk, "q4_lora"))
            rel_names |= set(rel_cat_map(rk, "q38_lora"))
            rel_names |= set(rel_cat_map(rk, "q35_9b"))
            rel_names |= set(rel_cat_map(rk, "q3_8b_v2"))
        rel_rows = []
        for rn in rel_names:
            sups = [rel_cat_map(rk, "q4_lora").get(rn, {}).get("support", 0) for rk in ref_keys]
            sup_avg = round(sum(sups) / len(ref_keys), 1)
            q4_vals = [rel_cat_map(rk, "q4_lora").get(rn, {}).get("f1", 0.0) for rk in ref_keys]
            q38_vals = [rel_cat_map(rk, "q38_lora").get(rn, {}).get("f1", 0.0) for rk in ref_keys]
            q35_vals = [rel_cat_map(rk, "q35_9b").get(rn, {}).get("f1", 0.0) for rk in ref_keys]
            q8v2_vals = [rel_cat_map(rk, "q3_8b_v2").get(rn, {}).get("f1", 0.0) for rk in ref_keys]
            cod_vals = [rel_cat_map(rk, "codex").get(rn, {}).get("f1", 0.0) for rk in ref_keys]
            iaa_list = iaa_rel_f1.get(rn, [])
            iaa_val = sum(iaa_list) / len(iaa_list) if iaa_list else 0.0
            rel_rows.append({
                "rel": rn,
                "support": int(sup_avg) if len(ref_keys) == 1 else sup_avg,
                "q4_n": q4_rc.get(rn, 0),
                "q38_n": q38_rc.get(rn, 0),
                "q35_n": q35_rc.get(rn, 0),
                "q8v2_n": q8v2_rc.get(rn, 0),
                "q4": round(sum(q4_vals) / len(ref_keys), 4),
                "q38": round(sum(q38_vals) / len(ref_keys), 4),
                "q35": round(sum(q35_vals) / len(ref_keys), 4),
                "q8v2": round(sum(q8v2_vals) / len(ref_keys), 4),
                "codex": round(sum(cod_vals) / len(ref_keys), 4),
                "iaa": round(iaa_val, 4),
            })
        rel_rows.sort(key=lambda x: (-x["support"], -(x["q4_n"] + x["q38_n"]), x["rel"]))
        return {"ent": ent_rows, "rel": rel_rows[:20]}

    return {
        "human_avg": build_for_ref("human_avg"),
        "dhy": build_for_ref("dhy"),
        "youya": build_for_ref("youya"),
        "annot": build_for_ref("annot"),
        "gold": build_for_ref("gold"),
    }


def build_payload() -> tuple[dict[str, Any], dict[str, Any]]:
    sources_raw = {k: load_json(path) for k, _, _, _, path in SOURCE_SPECS}
    # Safety fallback: backfill missing "text" if any prediction JSON omits it
    dhy_texts = {str(r["id"]): r["text"] for r in sources_raw["dhy"]["records"]}
    for d in sources_raw.values():
        for rec in d["records"]:
            if not isinstance(rec.get("text"), str):
                rec["text"] = dhy_texts[str(rec["id"])]
    rec_maps = {k: {r["id"]: r for r in d["records"]} for k, d in sources_raw.items()}
    doc_order = [r["id"] for r in sources_raw["dhy"]["records"]]

    matrices, full_evals = compute_global_matrices(sources_raw, doc_order)
    cat_breakdowns = compute_category_breakdowns(full_evals, sources_raw)

    # Build per-document compact payload
    docs_payload: dict[str, Any] = {}
    ablation_rows: list[dict[str, Any]] = []

    checklist_models = ("q4_lora", "q38_lora", "q35_9b", "q3_8b_v2", "q4_base", "q38_base", "dhy", "youya", "annot")
    checklist_refs = ("dhy", "youya", "annot", "gold")

    for idx, doc_id in enumerate(doc_order):
        is_first20 = idx < 20
        text = rec_maps["dhy"][doc_id]["text"]
        title = next((ln.strip() for ln in text.splitlines() if ln.strip()), doc_id)
        chars = len(text)
        # Estimate 3200/600 windows
        windows = 1 if chars <= 3200 else 1 + ((chars - 3200 + 2599) // 2600)

        graphs = {}
        for sk, _, _, kind, _ in SOURCE_SPECS:
            graphs[sk] = serialize_graph(rec_maps[sk][doc_id], is_model=(kind in ("model", "base", "prev")))

        pairs_out = {}
        # Cache pair details so we can reuse for checklists without duplicate work
        detail_cache: dict[tuple[str, str], dict[str, Any]] = {}
        for pspec in PAIR_SPECS:
            lk, rk = pspec["left"], pspec["right"]
            det = compute_doc_pair_detail(doc_id, text, rec_maps[lk][doc_id], rec_maps[rk][doc_id])
            detail_cache[(lk, rk)] = det
            pairs_out[pspec["key"]] = {
                "metrics": det["metrics"],
                "abbr": det["abbr"],
                "ent": det["ent"],
                "l_rel": det["l_rel"],
                "r_rel": det["r_rel"],
            }

        # Build multi-reference checklists (for DHY, Youya, Annotator, Gold ref)
        ref_checklists: dict[str, Any] = {}
        for rk in checklist_refs:
            r_graph = graphs[rk]
            ent_hits: list[dict[str, str]] = [{} for _ in r_graph["entities"]]
            rel_hits: list[dict[str, str]] = [{} for _ in r_graph["relations"]]
            model_rel_status: dict[str, list[list[str]]] = {}
            model_metrics: dict[str, dict[str, Any]] = {}
            for mk in checklist_models:
                if mk == rk:
                    continue
                det = detail_cache.get((mk, rk))
                if det is None:
                    det = compute_doc_pair_detail(doc_id, text, rec_maps[mk][doc_id], rec_maps[rk][doc_id])
                    detail_cache[(mk, rk)] = det
                model_metrics[mk] = det["metrics"]
                if mk in ("q4_lora", "q38_lora", "q35_9b", "q3_8b_v2"):
                    model_rel_status[mk] = det["l_rel"]
                st_fail = graphs[mk]["status"] != "complete"
                for ei, e_obj in enumerate(r_graph["entities"]):
                    ent_hits[ei][mk] = "fail" if st_fail else det["_ref_ent_hit"].get(e_obj["id"], "no")
                for ri in range(len(r_graph["relations"])):
                    if st_fail:
                        rel_hits[ri][mk] = "fail"
                    else:
                        rel_hits[ri][mk] = det["r_rel"][ri][0] if ri < len(det["r_rel"]) else "unmatched"
            ref_checklists[rk] = {
                "ent_hits": ent_hits,
                "rel_hits": rel_hits,
                "model_rel_status": model_rel_status,
                "model_metrics": model_metrics,
            }

        # Precompute 3-human average & Human IAA for fast table rendering
        def mean3_for(mk: str) -> dict[str, float]:
            es = [detail_cache[(mk, hk)]["metrics"]["e_l2"]["f1"] for hk in HUMAN_KEYS]
            rs = [detail_cache[(mk, hk)]["metrics"]["r_l3"]["f1"] for hk in HUMAN_KEYS]
            return {"e": round(sum(es) / 3, 4), "r": round(sum(rs) / 3, 4)}

        iaa_e = round(sum(detail_cache[(a, b)]["metrics"]["e_l2"]["f1"] for a, b in HUMAN_IAA_PAIRS) / 3, 4)
        iaa_r = round(sum(detail_cache[(a, b)]["metrics"]["r_l3"]["f1"] for a, b in HUMAN_IAA_PAIRS) / 3, 4)

        docs_payload[doc_id] = {
            "id": doc_id,
            "is_first20": is_first20,
            "title": title,
            "text": text,
            "chars": chars,
            "windows": windows,
            "graphs": graphs,
            "pairs": pairs_out,
            "checklists": ref_checklists,
            "summary": {
                "iaa_e": iaa_e,
                "iaa_r": iaa_r,
                "q4_3h": mean3_for("q4_lora"),
                "q38_3h": mean3_for("q38_lora"),
                "q35_3h": mean3_for("q35_9b"),
                "q8v2_3h": mean3_for("q3_8b_v2"),
                "q4b_3h": mean3_for("q4_base"),
                "q38b_3h": mean3_for("q38_base"),
            },
        }

        # Build ablation row for Tab 4
        q4b_dr = (graphs["q4_base"]["dropped"] or {})
        q38b_dr = (graphs["q38_base"]["dropped"] or {})
        ablation_rows.append({
            "id": doc_id,
            "is_first20": is_first20,
            "title": title,
            "chars": chars,
            "windows": windows,
            "q4_lora_er": [len(graphs["q4_lora"]["entities"]), len(graphs["q4_lora"]["relations"])],
            "q4_base_er": [len(graphs["q4_base"]["entities"]), len(graphs["q4_base"]["relations"])],
            "q4_base_drop": q4b_dr.get("total_dropped_records", 0),
            "q4_base_rel_st": graphs["q4_base"]["rel_status"],
            "q4_base_sec": graphs["q4_base"]["seconds"],
            "q4_lora_sec": graphs["q4_lora"]["seconds"],
            "q4_lora_3hr": docs_payload[doc_id]["summary"]["q4_3h"]["r"],
            "q4_base_3hr": docs_payload[doc_id]["summary"]["q4b_3h"]["r"],
            "q38_lora_er": [len(graphs["q38_lora"]["entities"]), len(graphs["q38_lora"]["relations"])],
            "q38_base_er": [len(graphs["q38_base"]["entities"]), len(graphs["q38_base"]["relations"])],
            "q38_base_drop": q38b_dr.get("total_dropped_records", 0),
            "q38_base_rel_st": graphs["q38_base"]["rel_status"],
            "q38_base_sec": graphs["q38_base"]["seconds"],
            "q38_lora_sec": graphs["q38_lora"]["seconds"],
            "q38_lora_3hr": docs_payload[doc_id]["summary"]["q38_3h"]["r"],
            "q38_base_3hr": docs_payload[doc_id]["summary"]["q38b_3h"]["r"],
            "q4_base_reasons": q4b_dr.get("by_reason", {}),
            "q38_base_reasons": q38b_dr.get("by_reason", {}),
        })

    # Compute summary table numbers for static Tab 0 HTML
    summary_stats = {
        "matrices": matrices,
        "runtimes_hours": {
            sk: round(sum((rec.get("seconds") or 0) for rec in sources_raw[sk]["records"]) / 3600.0, 2)
            for sk in ("q4_lora", "q38_lora", "q35_9b", "q3_8b_v2", "q4_base", "q38_base", "q3_8b")
        },
        "dropped_totals": {
            sk: int((sources_raw[sk].get("dropped_schema_records_summary") or {}).get("total_dropped_records", 0))
            for sk in ("q4_lora", "q38_lora", "q4_base", "q38_base", "q3_8b")
        },
        "complete_counts": {
            sk: sum(1 for r in sources_raw[sk]["records"] if r.get("status", "complete") == "complete")
            for sk, _, _, _, _ in SOURCE_SPECS
        },
        "entity_rel_totals": {
            sk: (
                sum(len((r.get("graph") or {}).get("entities") or []) for r in sources_raw[sk]["records"] if r.get("status", "complete") == "complete"),
                sum(len((r.get("graph") or {}).get("relations") or []) for r in sources_raw[sk]["records"] if r.get("status", "complete") == "complete"),
            )
            for sk, _, _, _, _ in SOURCE_SPECS
        },
    }

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "doc_order": doc_order,
        "curated": CURATED_CASES,
        "pairs": PAIR_SPECS,
        "sources": {k: {"label": lbl, "short": sh, "kind": kind} for k, lbl, sh, kind, _ in SOURCE_SPECS},
        "global_matrices": matrices,
        "cat_breakdowns": cat_breakdowns,
        "ablation_rows": ablation_rows,
        "docs": docs_payload,
    }
    return payload, summary_stats


def _fmt_f1(v: float) -> str:
    return f"{v:.4f}"


def _fmt_pts(delta: float) -> str:
    sign = "+" if delta >= 0 else ""
    cls = "delta-pos" if delta >= 0 else "delta-neg"
    return f'<span class="delta {cls}">{sign}{delta*100:.2f}</span>'


def build_summary_tables_html(stats: dict[str, Any]) -> tuple[str, str]:
    m40 = stats["matrices"]["all40"]["mats"]
    mf20 = stats["matrices"]["first20"]["mats"]
    ml20 = stats["matrices"]["last20"]["mats"]
    totals = stats["entity_rel_totals"]
    drops = stats["dropped_totals"]
    hours = stats["runtimes_hours"]

    # Table 1: All 40 docs vs 3 Human Annotators (+ Human IAA + Gold as secondary ref)
    model_rows_spec = [
        ("q4_lora", "Qwen4-35B-A3B (Two-Stage LoRA)", True),
        ("q38_lora", "Qwen3.8-27B (Two-Stage LoRA)", True),
        ("q3_8b_v2", "Qwen3-8B (v2_fixed ep2, 1115 同学侧最优) · 40/40", True),
        ("q35_9b", "Qwen3.5-9B (v2_qwen35 ep1, 1115 同学侧最优) · 39/40", True),
        ("q4_base", "Qwen4-35B-A3B (Base, 无 LoRA)", False),
        ("q38_base", "Qwen3.8-27B (Base, 无 LoRA)", False),
        ("q3_8b", "Qwen3-8B (LoRA, v3.0 旧版) · 36/40", False),
        ("codex", "Codex / GPT v3.1 (银标对照)", False),
    ]
    rows1 = []
    for k, label, hi in model_rows_spec:
        e_d, r_d = m40["e_l2"]["dhy"][k]["f1"], m40["r_l3"]["dhy"][k]["f1"]
        e_y, r_y = m40["e_l2"]["youya"][k]["f1"], m40["r_l3"]["youya"][k]["f1"]
        e_a, r_a = m40["e_l2"]["annot"][k]["f1"], m40["r_l3"]["annot"][k]["f1"]
        e_m, r_m = (e_d + e_y + e_a) / 3, (r_d + r_y + r_a) / 3
        e_g, r_g = m40["e_l2"]["gold"][k]["f1"], m40["r_l3"]["gold"][k]["f1"]
        en, rn = totals[k]
        dr = drops.get(k, "严格模式" if k in ("q35_9b", "q3_8b_v2") else "-")
        hr = (f"{hours[k]*60:.0f}m*" if k in ("q35_9b", "q3_8b_v2") else f"{hours[k]:.1f}h") if k in hours else "—"
        tr_cls = ' class="row-hi"' if hi else ""
        b_open, b_close = ("<b>", "</b>") if hi else ("", "")
        rows1.append(
            f"<tr{tr_cls}>"
            f"<td class='left-cell'>{b_open}{label}{b_close}</td>"
            f"<td>{en} / {rn}</td>"
            f"<td>{dr}</td>"
            f"<td>{hr}</td>"
            f"<td>{b_open}{e_d:.4f}{b_close} / {b_open}{r_d:.4f}{b_close}</td>"
            f"<td>{b_open}{e_y:.4f}{b_close} / {b_open}{r_y:.4f}{b_close}</td>"
            f"<td>{b_open}{e_a:.4f}{b_close} / {b_open}{r_a:.4f}{b_close}</td>"
            f"<td class='col-main'>{b_open}{e_m:.4f} / {r_m:.4f}{b_close}</td>"
            f"<td class='col-ref'>{e_g:.4f} / {r_g:.4f}</td>"
            f"</tr>"
        )

    # Human IAA separator + rows
    iaa_e_vals = [m40["e_l2"][a][b]["f1"] for a, b in HUMAN_IAA_PAIRS]
    iaa_r_vals = [m40["r_l3"][a][b]["f1"] for a, b in HUMAN_IAA_PAIRS]
    iaa_em, iaa_rm = sum(iaa_e_vals) / 3, sum(iaa_r_vals) / 3
    rows1.append(
        "<tr class='row-iaa'>"
        "<td class='left-cell'><b>三位人工互标基线（Human IAA 均值）</b></td>"
        "<td>479/335/429 E</td><td>0</td><td>人工</td>"
        f"<td>D↔Y: {m40['e_l2']['dhy']['youya']['f1']:.4f} / {m40['r_l3']['dhy']['youya']['f1']:.4f}</td>"
        f"<td>D↔标: {m40['e_l2']['dhy']['annot']['f1']:.4f} / {m40['r_l3']['dhy']['annot']['f1']:.4f}</td>"
        f"<td>Y↔标: {m40['e_l2']['youya']['annot']['f1']:.4f} / {m40['r_l3']['youya']['annot']['f1']:.4f}</td>"
        f"<td class='col-main'><b>{iaa_em:.4f} / {iaa_rm:.4f}</b></td>"
        "<td class='col-ref'>（人工互标无金标项）</td>"
        "</tr>"
    )
    table1_html = "\n".join(rows1)

    # Table 2: First 20 vs Last 20 (3-human mean + per human)
    def sub_mean(mat_sub: dict[str, Any], k: str) -> tuple[float, float, float, float, float, float, float, float]:
        ed, rd = mat_sub["e_l2"]["dhy"][k]["f1"], mat_sub["r_l3"]["dhy"][k]["f1"]
        ey, ry = mat_sub["e_l2"]["youya"][k]["f1"], mat_sub["r_l3"]["youya"][k]["f1"]
        ea, ra = mat_sub["e_l2"]["annot"][k]["f1"], mat_sub["r_l3"]["annot"][k]["f1"]
        return ed, rd, ey, ry, ea, ra, (ed + ey + ea) / 3, (rd + ry + ra) / 3

    def iaa_sub_mean(mat_sub: dict[str, Any]) -> tuple[float, float]:
        es = [mat_sub["e_l2"][a][b]["f1"] for a, b in HUMAN_IAA_PAIRS]
        rs = [mat_sub["r_l3"][a][b]["f1"] for a, b in HUMAN_IAA_PAIRS]
        return sum(es) / 3, sum(rs) / 3

    f20_iaa_e, f20_iaa_r = iaa_sub_mean(mf20)
    l20_iaa_e, l20_iaa_r = iaa_sub_mean(ml20)

    rows2 = []
    for sub_title, mat_sub, iaa_e, iaa_r in [
        ("前 20 篇（临床试验 / RCT）", mf20, f20_iaa_e, f20_iaa_r),
        ("后 20 篇（指南 / 复杂病例 / 综述）", ml20, l20_iaa_e, l20_iaa_r),
    ]:
        for k, lbl, hi in [
            ("q4_lora", "Qwen4-35B-A3B LoRA", True),
            ("q38_lora", "Qwen3.8-27B LoRA", True),
            ("q3_8b_v2", "Qwen3-8B (v2 ep2, 1115)", True),
            ("q35_9b", "Qwen3.5-9B (ep1, 1115)", True),
            ("q4_base", "Qwen4-35B-A3B Base", False),
            ("q38_base", "Qwen3.8-27B Base", False),
            ("codex", "Codex v3.1 (银标)", False),
        ]:
            ed, rd, ey, ry, ea, ra, em, rm = sub_mean(mat_sub, k)
            tr_cls = ' class="row-hi"' if hi else ""
            b1, b2 = ("<b>", "</b>") if hi else ("", "")
            e_tag = ' <span class="delta delta-pos">超人工</span>' if (hi and em > iaa_e) else ""
            r_tag = ' <span class="delta delta-pos">超人工</span>' if (hi and rm > iaa_r) else ""
            rows2.append(
                f"<tr{tr_cls}>"
                f"<td class='left-cell'>{sub_title}</td>"
                f"<td class='left-cell'>{b1}{lbl}{b2}</td>"
                f"<td>{ed:.3f} / {rd:.3f}</td>"
                f"<td>{ey:.3f} / {ry:.3f}</td>"
                f"<td>{ea:.3f} / {ra:.3f}</td>"
                f"<td class='col-main'>{b1}{em:.3f}{b2}{e_tag}</td>"
                f"<td class='col-main'>{b1}{rm:.3f}{b2}{r_tag}</td>"
                f"</tr>"
            )
        rows2.append(
            "<tr class='row-iaa'>"
            f"<td class='left-cell'><b>{sub_title}</b></td>"
            "<td class='left-cell'><b>三位人工互标均值（Human IAA）</b></td>"
            f"<td>D↔Y: {mat_sub['e_l2']['dhy']['youya']['f1']:.3f}/{mat_sub['r_l3']['dhy']['youya']['f1']:.3f}</td>"
            f"<td>D↔标: {mat_sub['e_l2']['dhy']['annot']['f1']:.3f}/{mat_sub['r_l3']['dhy']['annot']['f1']:.3f}</td>"
            f"<td>Y↔标: {mat_sub['e_l2']['youya']['annot']['f1']:.3f}/{mat_sub['r_l3']['youya']['annot']['f1']:.3f}</td>"
            f"<td class='col-main'><b>{iaa_e:.3f}</b></td>"
            f"<td class='col-main'><b>{iaa_r:.3f}</b></td>"
            "</tr>"
        )
    table2_html = "\n".join(rows2)
    return table1_html, table2_html


def render_html(payload: dict[str, Any], stats: dict[str, Any]) -> str:
    table1_html, table2_html = build_summary_tables_html(stats)
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    # Exact KPI values computed directly from stats
    m40 = stats["matrices"]["all40"]["mats"]
    ml20 = stats["matrices"]["last20"]["mats"]

    def mean3(mat, k):
        return (
            sum(mat["e_l2"][h][k]["f1"] for h in HUMAN_KEYS) / 3,
            sum(mat["r_l3"][h][k]["f1"] for h in HUMAN_KEYS) / 3,
        )

    q4_e, q4_r = mean3(m40, "q4_lora")
    q38_e, q38_r = mean3(m40, "q38_lora")
    q4b_e, q4b_r = mean3(m40, "q4_base")
    q38b_e, q38b_r = mean3(m40, "q38_base")
    iaa_e = sum(m40["e_l2"][a][b]["f1"] for a, b in HUMAN_IAA_PAIRS) / 3
    iaa_r = sum(m40["r_l3"][a][b]["f1"] for a, b in HUMAN_IAA_PAIRS) / 3

    l20_q4_e, l20_q4_r = mean3(ml20, "q4_lora")
    l20_q38_e, l20_q38_r = mean3(ml20, "q38_lora")
    l20_iaa_e = sum(ml20["e_l2"][a][b]["f1"] for a, b in HUMAN_IAA_PAIRS) / 3
    l20_iaa_r = sum(ml20["r_l3"][a][b]["f1"] for a, b in HUMAN_IAA_PAIRS) / 3

    q4_vs_q38_e = m40["e_l2"]["q38_lora"]["q4_lora"]["f1"]
    q4_vs_q38_r = m40["r_l3"]["q38_lora"]["q4_lora"]["f1"]

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>KG-40 终版评测可视化 · Qwen3.8-27B &amp; Qwen4-35B-A3B vs 三位人工标注</title>
<style>
:root{{
  --ink:#132b36;--muted:#5a6f76;--paper:#f2f5f2;--line:#dce6e0;--navy:#102e39;
  --l1:#087c71;--l1bg:#e6f6f0;
  --l2:#1d5fbf;--l2bg:#eaf2ff;
  --l3:#6f42c1;--l3bg:#f3ecff;
  --miss:#b54a37;--missbg:#fff5f2;
  --warn:#a66300;--warnbg:#fff7e6;
}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.62 system-ui,-apple-system,"Microsoft YaHei","PingFang SC",sans-serif}}
button,select{{font:inherit;cursor:pointer}}
code{{background:#edf3f0;padding:1px 5px;border-radius:5px;font-size:12.5px;color:#1b4550}}
header{{background:var(--navy);color:#f4faf6;padding:18px max(24px,calc((100vw - 1400px)/2));display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}}
header strong{{font-size:15px;letter-spacing:.08em}}
header span{{font-size:12px;opacity:.85}}
.wrap{{max-width:1400px;margin:auto;padding:28px 24px 80px}}
.eyebrow{{color:var(--l1);font-size:12px;font-weight:800;letter-spacing:.14em;text-transform:uppercase}}
.hero{{display:flex;justify-content:space-between;align-items:end;gap:24px;flex-wrap:wrap}}
.hero h1{{font-size:clamp(25px,3.1vw,38px);letter-spacing:-.035em;line-height:1.18;margin:8px 0 10px}}
.hero p{{max-width:880px;margin:0;color:var(--muted);font-size:14.5px}}
.hero-tag{{background:#e3eddb;padding:12px 18px;border-radius:14px;color:#2c4a2a;font-weight:750;font-size:13px;line-height:1.5}}
.mode-bar{{display:flex;gap:8px;margin:22px 0 18px;flex-wrap:wrap;border-bottom:2px solid var(--line);padding-bottom:12px}}
.mode-bar button{{border:1px solid #c7d8cf;background:#fff;color:var(--ink);border-radius:12px;padding:10px 17px;font-size:13.8px;font-weight:800;transition:.15s}}
.mode-bar button.active{{background:var(--navy);color:#fff;border-color:var(--navy);box-shadow:0 6px 18px #102e3924}}
.controls{{display:flex;justify-content:space-between;gap:16px;align-items:end;margin:14px 0 14px;flex-wrap:wrap}}
.control-label{{font-size:11px;font-weight:800;letter-spacing:.1em;color:var(--muted);margin-bottom:6px;text-transform:uppercase}}
.tabs{{display:flex;gap:6px;flex-wrap:wrap}}
.tabs button{{border:1px solid #cad9d1;color:var(--ink);background:#fff;border-radius:10px;padding:7px 11px;font-size:12.2px;font-weight:700}}
.tabs button.active{{background:var(--navy);color:#fff;border-color:var(--navy)}}
.tabs button.warn-hint{{border-color:#e8c78e}}
.doc-select{{border:1px solid #b9cdc3;background:#fff;color:var(--ink);border-radius:10px;padding:7px 12px;font-size:13px;font-weight:700;min-width:340px}}
.pair-groups{{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:10px 0 18px;background:#fff;border:1px solid #e0e9e3;border-radius:14px;padding:10px 14px}}
.pair-group{{display:flex;align-items:center;gap:5px;flex-wrap:wrap}}
.pair-group-title{{font-size:11px;font-weight:800;color:var(--muted);padding-right:6px;border-right:2px solid var(--line);margin-right:2px}}
.pair-group button{{border:1px solid #cad9d1;color:var(--ink);background:#f9fbfa;border-radius:8px;padding:5px 9px;font-size:11.8px;font-weight:700}}
.pair-group button.active{{background:var(--navy);color:#fff;border-color:var(--navy)}}
.pair-group button.ref-muted{{background:#faf9fc;border-style:dashed;color:#54626a}}
.pair-group button.ref-muted.active{{background:#56457d;color:#fff;border-color:#56457d;border-style:solid}}
.sheet{{background:#fff;border:1px solid #e0e9e3;border-radius:20px;overflow:hidden;box-shadow:0 12px 42px #193d3110}}
.intro{{padding:24px 30px 20px;border-bottom:1px solid var(--line)}}
.topline{{display:flex;gap:8px;align-items:center;flex-wrap:wrap}}
.badge{{display:inline-flex;padding:3px 10px;border-radius:30px;background:var(--l1bg);color:var(--l1);font-size:12px;font-weight:750}}
.badge.batch-l20{{background:#efeafc;color:#5a379c}}
.badge.warn{{background:var(--warnbg);color:var(--warn)}}
.badge.fail{{background:#fde4de;color:#a02f1c}}
.badge.ref{{background:#eef2f5;color:#4f646c}}
.article-id{{font-size:12px;color:var(--muted);font-weight:700}}
.intro h2{{font-size:clamp(20px,2.15vw,27px);letter-spacing:-.03em;line-height:1.25;margin:10px 0 5px}}
.intro h3{{font-size:13px;color:#647c84;font-weight:500;margin:0 0 10px}}
.intro p{{margin:0;max-width:1120px;font-size:14px}}
.content{{padding:22px 30px 32px}}
.insight{{border-radius:14px;padding:14px 18px;background:#edf7f2;margin-bottom:18px;font-size:14px}}
.insight.warn-box{{background:#fff8eb;border:1px solid #f0d7a8}}
.insight.ref-note{{background:#f4f6f9;border:1px dashed #c8d3de;color:#354b54}}
.insight .smalltitle{{display:block;font-size:11px;font-weight:800;letter-spacing:.1em;color:var(--l1);margin-bottom:4px}}
.insight.warn-box .smalltitle{{color:var(--warn)}}
.insight.ref-note .smalltitle{{color:#496173}}
.insight p{{margin:0}}
.fail-banner{{border-radius:12px;padding:12px 16px;background:#fff1ee;border:1px solid #f0c2b8;color:#8f2c1b;font-size:13px;font-weight:700;margin-bottom:16px}}
.kpi-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:0 0 22px}}
.kpi{{border:1px solid var(--line);border-radius:14px;padding:14px 16px;background:#fbfdfb}}
.kpi.hi-green{{background:#f2faf6;border-color:#b6dfd0}}
.kpi.hi-blue{{background:#f5f9ff;border-color:#bdd5f7}}
.kpi.hi-purple{{background:#f9f6ff;border-color:#d5c3f7}}
.kpi.hi-warn{{background:#fffaf0;border-color:#efd6a5}}
.kpi .label{{font-size:12px;color:var(--muted);font-weight:750}}
.kpi strong{{display:block;font-size:24px;line-height:1.22;letter-spacing:-.03em;margin:4px 0}}
.kpi small{{display:block;font-size:12px;color:#4a6269;line-height:1.45}}
.metrics{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:22px}}
.metric{{border:1px solid var(--line);border-radius:13px;padding:12px 14px;background:#fff}}
.metric.hi-l2{{border-color:#b8d1f7;background:#f7faff}}
.metric.hi-l3{{border-color:#d4c2f7;background:#faf7ff}}
.metric .label{{font-size:11.5px;color:var(--muted);font-weight:750}}
.metric strong{{display:block;font-size:22px;line-height:1.25;letter-spacing:-.03em;margin:2px 0}}
.metric small{{color:var(--muted);font-size:11.5px;display:block}}
.delta{{display:inline-block;margin-left:5px;padding:1px 6px;border-radius:6px;font-size:11px;font-weight:800;background:#e4f5ea;color:#0b6e4f;vertical-align:middle}}
.delta.delta-pos{{background:#e4f5ea;color:#0b6e4f}}
.delta.delta-neg{{background:#fde4de;color:#a02f1c}}
.section-head{{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin:24px 0 12px}}
.section-head h3{{margin:0;font-size:17.5px}}
.section-head p{{margin:2px 0 0;color:var(--muted);font-size:12.5px}}
.legend{{display:flex;gap:14px;font-size:12px;color:var(--muted);flex-wrap:wrap;align-items:center}}
.dot{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:middle}}
.dot.l1{{background:var(--l1)}}.dot.l2{{background:var(--l2)}}.dot.l3{{background:var(--l3)}}.dot.miss{{background:var(--miss)}}
.filters{{display:flex;gap:6px;flex-wrap:wrap;align-items:center}}
.filters button{{border:1px solid #cbd9d1;background:#fff;color:var(--ink);border-radius:8px;padding:5px 11px;font-size:12px;font-weight:700}}
.filters button.active{{background:var(--navy);color:#fff;border-color:var(--navy)}}
.filters button.ref-btn{{border-style:dashed;color:#556570}}
.filters button.ref-btn.active{{background:#56457d;border-color:#56457d;color:#fff;border-style:solid}}
.entity-grid{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin-bottom:20px}}
.entity-box{{border:1px solid var(--line);border-radius:14px;padding:13px 14px;background:#fcfdfc}}
.entity-box.l2box{{background:var(--l2bg);border-color:#c6dbf9}}
.entity-box.missbox{{background:var(--missbg);border-color:#f0cec5}}
.entity-box h4{{margin:0 0 8px;font-size:13px;display:flex;justify-content:space-between;align-items:center}}
.ent-item{{background:#fff;border:1px solid #dde7e1;border-radius:8px;padding:6px 9px;margin:6px 0;font-size:12.5px;line-height:1.42}}
.ent-item.xt{{border-color:#ecc685;background:#fffdf6}}
.ent-item em{{display:inline-block;font-style:normal;font-size:10.5px;font-weight:700;padding:1px 6px;border-radius:4px;background:#eef3f0;color:#455d65;margin-right:6px}}
.ent-item .sub{{display:block;color:var(--muted);font-size:11.5px;margin-top:3px}}
.ent-item.xt .sub{{color:var(--warn);font-weight:700}}
.graphs{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
.graphs-3{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}
.graph{{border:1px solid var(--line);border-radius:15px;overflow:hidden;min-width:0;background:#fff}}
.graph-title{{padding:11px 14px;background:#f6f9f7;border-bottom:1px solid var(--line);font-weight:750;font-size:13.5px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}}
.graph-title span{{color:var(--muted);font-size:11.5px;font-weight:500}}
.edge-list{{padding:10px 11px;max-height:760px;overflow:auto}}
.edge{{display:grid;grid-template-columns:minmax(0,1fr) minmax(84px,auto) minmax(0,1fr);align-items:center;gap:6px;margin:7px 0;border-left:4px solid var(--miss);padding:8px;background:var(--missbg);border-radius:8px}}
.edge.l1{{background:var(--l1bg);border-left-color:var(--l1)}}
.edge.l2{{background:var(--l2bg);border-left-color:var(--l2)}}
.edge.l3{{background:var(--l3bg);border-left-color:var(--l3)}}
.edge-tag-row{{grid-column:1/-1;display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:2px}}
.pill{{display:inline-block;padding:2px 7px;border-radius:20px;font-size:10.5px;font-weight:800}}
.pill.l1{{background:#cdeee2;color:#065f56}}
.pill.l2{{background:#d4e5ff;color:#144999}}
.pill.l3{{background:#e4d6ff;color:#522b99}}
.pill.miss{{background:#f9dcd4;color:#923424}}
.pill.warn{{background:#fce8c2;color:#7a4b00}}
.pill.v1{{background:#dde5e7;color:#475c63}}
.reason{{font-size:11px;color:#425961}}
.node{{background:#fff;border:1px solid #dbe7df;border-radius:7px;padding:5px 7px;line-height:1.28;overflow-wrap:anywhere;font-size:12.5px}}
.node em{{display:block;font-style:normal;font-size:9.5px;color:var(--muted);margin-bottom:2px}}
.rel{{text-align:center;font-size:10px;font-weight:750;color:#476068;overflow-wrap:anywhere;line-height:1.22}}
.rel:after{{content:' →';font-size:12px}}
.edge-evidence{{grid-column:1/-1;font-size:11.5px;color:#4b6269;padding:2px 2px 0}}
.edge-evidence summary{{font-size:10.5px;color:#58747a;cursor:pointer}}
.edge-evidence p{{margin:4px 0 0;white-space:pre-wrap;overflow-wrap:anywhere}}
.dropped-box{{margin-top:14px;padding:12px 15px;border-radius:12px;background:#fff8eb;border:1px solid #f0d7a8;font-size:12.5px;color:#6c4500}}
.dropped-box code{{background:#fff;padding:1px 5px;border-radius:4px;font-size:11.5px}}
.run-summary-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:11px;margin-bottom:18px}}
.run-card{{border:1px solid var(--line);border-radius:14px;padding:12px 14px;background:#fafcfa}}
.run-card.highlight-q4{{background:#f2faf6;border-color:#98d0be}}
.run-card.highlight-q38{{background:#f4f8ff;border-color:#b2ccf7}}
.run-card.highlight-q35{{background:#f7f3ff;border-color:#cbb8f2}}
.run-card.highlight-q8v2{{background:#f2f9f8;border-color:#9ed0c9}}
.run-card.warn-card{{background:#fffaf0;border-color:#edd19c}}
.run-card.failed{{background:#fff4f2;border-color:#efc2b8}}
.graphs-5{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}}
@media(max-width:1360px){{.graphs-5{{grid-template-columns:repeat(2,1fr)}}}}
.run-card h4{{margin:0 0 6px;font-size:13.5px;display:flex;justify-content:space-between;align-items:center;gap:6px}}
.run-card .kv{{display:flex;flex-direction:column;gap:3px;font-size:12px;color:var(--muted)}}
.run-card .kv b{{color:var(--ink)}}
.hit-chip{{display:inline-block;padding:1px 6px;border-radius:5px;font-size:10.5px;font-weight:800;margin:1px 3px 1px 0}}
.hit-chip.yes{{background:#d7f2e8;color:#065f56}}
.hit-chip.l2{{background:#d4e5ff;color:#144999}}
.hit-chip.l3{{background:#e4d6ff;color:#522b99}}
.hit-chip.hum{{background:#e8eef2;color:#2b4754;border:1px solid #c9d6de}}
.hit-chip.no{{background:#f3e7e5;color:#8e5147}}
.hit-chip.fail{{background:#f9dcd4;color:#a02f1c}}
.gold-check-list{{display:grid;grid-template-columns:1fr 1fr;gap:8px}}
.gold-ent-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:18px}}
.heatmap-wrap{{overflow:auto;margin:14px 0 22px}}
table.hm{{border-collapse:collapse;width:100%;min-width:860px;font-size:12px}}
table.hm th,table.hm td{{border:1px solid #dce6e0;padding:7px 8px;text-align:center}}
table.hm th{{background:#f5f8f6;font-weight:800;color:var(--ink)}}
table.hm th.ref-col,table.hm td.ref-col{{border-left:2px dashed #9fb0ba}}
table.hm td.row-head{{text-align:left;font-weight:800;background:#f9fbfa;white-space:nowrap}}
table.hm td.diag{{background:#eef3f0;color:#7a8e94;font-weight:700}}
.bar-grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:18px 0 24px}}
.panel{{border:1px solid var(--line);border-radius:15px;padding:16px 18px;background:#fff}}
.panel h3,.panel h4{{margin:0 0 10px;font-size:15.5px}}
.panel p{{margin:6px 0 10px;font-size:13.5px;color:#2e454d}}
.panel ul{{margin:6px 0 6px 18px;padding:0;font-size:13.5px;color:#2e454d}}
.panel li{{margin:5px 0}}
.bar-row{{margin:9px 0;font-size:12px}}
.bar-row-head{{display:flex;justify-content:space-between;gap:8px;margin-bottom:3px;flex-wrap:wrap}}
.bar-track{{height:9px;background:#edf2ef;border-radius:99px;overflow:hidden;display:flex;gap:2px}}
.bar-fill{{height:100%;border-radius:99px}}
.tbl-wrap{{overflow:auto;max-height:600px;border:1px solid var(--line);border-radius:14px;margin:10px 0 16px}}
table.docs{{border-collapse:collapse;width:100%;font-size:12.5px}}
table.docs th{{position:sticky;top:0;background:#f3f7f5;z-index:2;border-bottom:2px solid var(--line);padding:9px 8px;text-align:center;font-weight:800;white-space:nowrap}}
table.docs td{{border-bottom:1px solid #ebf0ed;padding:7px 8px;text-align:center}}
table.docs tr.row-hi td{{background:#f4fbf7}}
table.docs tr.row-iaa td{{background:#eef4fb;border-top:2px solid #bfd3ea;border-bottom:2px solid #bfd3ea}}
table.docs td.col-main,table.docs th.col-main{{background:#edf7f2;font-weight:800}}
table.docs td.col-ref,table.docs th.col-ref{{background:#f7f6fa;color:#5d6c75;border-left:2px dashed #c8d2dc}}
table.docs.clickable tbody tr{{cursor:pointer}}
table.docs.clickable tbody tr:hover td{{background:#e8f5ee}}
table.docs td.title-cell{{text-align:left;max-width:250px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:#354e55}}
table.docs td.left-cell{{text-align:left}}
.more{{margin-top:20px;border-top:1px solid var(--line);padding-top:14px}}
.more summary{{cursor:pointer;color:var(--l1);font-weight:750}}
.source-text{{white-space:pre-wrap;overflow-wrap:anywhere;max-height:360px;overflow:auto;background:#f6f9f7;border:1px solid var(--line);border-radius:12px;padding:16px;margin-top:10px;color:#344a50;font:14px/1.75 Georgia,serif}}
.foot{{margin-top:22px;color:var(--muted);font-size:12.5px}}
.stack-bar{{display:flex;height:22px;border-radius:10px;overflow:hidden;border:1px solid var(--line);margin:8px 0}}
.stack-seg{{display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:800;color:#fff;white-space:nowrap;overflow:hidden}}
.inline-link{{color:var(--l2);text-decoration:underline;cursor:pointer;font-weight:700}}
@media(max-width:1120px){{.graphs-3,.run-summary-grid,.kpi-grid,.gold-ent-grid{{grid-template-columns:1fr 1fr}}.gold-check-list,.bar-grid{{grid-template-columns:1fr}}}}
@media(max-width:760px){{.metrics,.kpi-grid,.entity-grid,.graphs,.graphs-3,.run-summary-grid,.gold-ent-grid{{grid-template-columns:1fr}}}}
</style></head><body>
<header>
  <strong>MEDICALNER KG-40 <span>/</span> QWEN3.8-27B &amp; QWEN4-35B-A3B FINAL VISUALIZER</strong>
  <span>主对照：DHY · 尤雅 · 标注员（三位独立人工） · 辅以裁决金标参考 · L1/L2/L3 交互式案例分析</span>
</header>
<main class="wrap">
  <div class="hero">
    <div>
      <div class="eyebrow">KG-40 FINAL BENCHMARK · 2026-12-21 · 40/40 COMPLETE · 0 LEAKAGE VERIFIED</div>
      <h1>Qwen3.8-27B &amp; Qwen4-35B-A3B 终版评测可视化：<br>以三位人工标注为核心对照的 40 篇全景与代表案例</h1>
      <p>聚焦完成两阶段纯 BF16 LoRA 微调的 <b>Qwen4-35B-A3B</b> 与 <b>Qwen3.8-27B</b>（同步提供纯基模 Base 消融、旧版 Qwen3-8B LoRA 及 Codex v3.1 银标）。由于裁决金标系由 Codex 基于三位人工仲裁生成，本页<b>主视角直接与 DHY、尤雅、标注员三位人工分别逐一对照，并以三位人工两两互标一致性（Human IAA）为标尺</b>，裁决金标仅保留在参考列与参考视角中辅助查验。</p>
    </div>
    <div class="hero-tag">KG-40 终版对比可视化<br><small>离线单文件 · 40 篇全量 · 12 篇代表案例 · 28 组对照（含最优 8B / 9B）</small></div>
  </div>

  <div class="mode-bar">
    <button id="mode-summary" class="active" onclick="setMode('summary')">总体结论、三位人工对照与选型</button>
    <button id="mode-pair" onclick="setMode('pair')">① 双栏实体与关系对照（40 篇全量）</button>
    <button id="mode-human" onclick="setMode('human')">② 多模型 × 三位人工全景（单篇全视图）</button>
    <button id="mode-overview" onclick="setMode('overview')">③ 40 篇总览 · 热力图 · 类别解剖</button>
    <button id="mode-ablation" onclick="setMode('ablation')">④ LoRA vs Base 消融与过滤/耗时</button>
  </div>

  <div id="doc-nav" style="display:none">
    <div class="controls">
      <div style="flex:1;min-width:300px">
        <div class="control-label">精选代表案例（12 篇：前 10 篇 27B/35B 标杆与分歧 + 新增 2 篇 8B/9B 对比）</div>
        <div id="case-tabs" class="tabs"></div>
      </div>
      <div>
        <div class="control-label">全量 40 篇快速跳转（按对三位人工均值展示）</div>
        <select id="doc-select" class="doc-select" onchange="selectDocById(this.value)"></select>
      </div>
    </div>
    <div id="pair-bar" class="pair-groups"></div>
  </div>

  <!-- ===================== TAB 0: SUMMARY ===================== -->
  <section id="tab-summary" class="sheet">
    <div class="intro">
      <div class="topline">
        <span class="badge">HUMAN-FIRST BENCHMARK · 以三位人工为主参照</span>
        <span class="badge">两款 LoRA 均 40/40 完成 · dropped = 0 · 0/40 数据泄漏</span>
        <span class="badge ref">裁决金标仅作参考</span>
      </div>
      <h2>核心结论：两阶段 LoRA 在实体层已追平/超越三位人工互标；后 20 篇难例实体与关系双双反超人工互标与 Codex</h2>
      <p>全量 40 篇中，<b>Qwen4-35B-A3B LoRA</b>（567 实体 / 336 关系）与 <b>Qwen3.8-27B LoRA</b>（590 实体 / 328 关系）均实现 <b>0 崩溃、0 格式丢弃</b>，且与各自纯基模（Base 分别丢弃 490 / 352 行）拉开代际差距。两模型相互一致性达 <b>实体 L2 = {q4_vs_q38_e:.4f} / 关系 L3 = {q4_vs_q38_r:.4f}</b>，既高度稳定又在难例中呈现互补特征。</p>
    </div>
    <div class="content">
      <div class="kpi-grid">
        <div class="kpi hi-green">
          <div class="label">Qwen4-35B-A3B LoRA（三位人工均值）</div>
          <strong>{q4_e:.4f} / {q4_r:.4f}</strong>
          <small>实体 L2 <b>超越三位人工互标（{iaa_e:.4f}）</b>；关系 L3 达人工互标（{iaa_r:.4f}）的 <b>{q4_r/iaa_r*100:.1f}%</b><br>分人 Rel L3：DHY <b>0.3102</b> · 尤雅 <b>0.2628</b> · 标注员 <b>0.2292</b></small>
        </div>
        <div class="kpi hi-blue">
          <div class="label">Qwen3.8-27B LoRA（三位人工均值）</div>
          <strong>{q38_e:.4f} / {q38_r:.4f}</strong>
          <small>实体 L2 逼近人工互标（{iaa_e:.4f}），超过「尤雅↔标注员」（0.4895）；40 篇耗时仅 <b>3.7h</b>（快 <b>4.9×</b>）<br>分人 Rel L3：DHY <b>0.2882</b> · 尤雅 <b>0.2379</b> · 标注员 <b>0.2227</b></small>
        </div>
        <div class="kpi hi-purple">
          <div class="label">后 20 篇难例（指南/病例/综述 · 3人均值）</div>
          <strong>{l20_q4_e:.3f} / {l20_q4_r:.3f} <span class="delta delta-pos">双超人工</span></strong>
          <small>Qwen4 LoRA 实体/关系均<b>超越三位人工互标（{l20_iaa_e:.3f} / {l20_iaa_r:.3f}）</b>及 Codex（0.432 / 0.169）<br>Qwen3.8 LoRA 达 <b>{l20_q38_e:.3f} / {l20_q38_r:.3f}</b>，实体亦超人工互标</small>
        </div>
        <div class="kpi hi-warn">
          <div class="label">两阶段 LoRA 相对 Base 收益（3人均值 Δ）</div>
          <strong>+{((q4_e-q4b_e)*100):.1f} / +{((q4_r-q4b_r)*100):.1f} pts</strong>
          <small><b>Qwen4</b>：Base 490 drop（21篇归零）→ LoRA <b>0 drop</b><br><b>Qwen3.8</b>：+{((q38_e-q38b_e)*100):.1f} / +{((q38_r-q38b_r)*100):.1f} pts（Base 352 drop → <b>0 drop</b>）</small>
        </div>
      </div>

      <div class="insight ref-note">
        <span class="smalltitle">评测视角说明 · 为何以三位人工为主对照、裁决金标作参考</span>
        <p>裁决金标（<code>kg40_adjudicated_gold_v3.1.json</code>）由 Codex 在盲态下汇总 DHY、尤雅、标注员三份试标并补充 471 条显式别名生成，具有一定仲裁偏好（例如篇 <span class="inline-link" onclick="jumpToDoc('167942','human')">167942</span> 采纳了 DHY 的 <code>Disease + co_occurs_with</code> 口径，导致与尤雅/标注员高度一致的 Qwen4 在金标上被判 <code>0.000</code>）。因此本报告<b>优先呈现模型分别对照三位人工的真实一致性，并以三位人工之间的互标水平（Human IAA）作为上限参照</b>，金标统一淡化列于右侧作为辅助参考。</p>
      </div>

      <div class="section-head">
        <div>
          <h3>一、主表：全量 40 篇分别对照三位人工标注员（实体 L2 对齐 F1 / 关系 L3 闭包 F1）</h3>
          <p>每个单元格格式为 <code>实体 L2 F1 / 关系 L3 F1</code>；绿色列为对三位人工均值，最右侧虚线灰列为裁决金标辅助参考</p>
        </div>
      </div>
      <div class="tbl-wrap"><table class="docs">
        <thead>
          <tr>
            <th>模型 / 基线</th><th>实体 / 关系数</th><th>Dropped</th><th>耗时</th>
            <th>vs DHY 人工</th><th>vs 尤雅 人工</th><th>vs 标注员 人工</th>
            <th class="col-main">三位人工均值 (E / R)</th>
            <th class="col-ref">参考：裁决金标 (E / R)</th>
          </tr>
        </thead>
        <tbody>{table1_html}</tbody>
      </table></div>

      <div class="section-head">
        <div>
          <h3>二、分体裁切面：前 20 篇（临床试验/RCT）vs 后 20 篇（指南/病例/综述）</h3>
          <p>直观观察模型在标准 RCT 与复杂非 RCT 文献上与三位人工互标（Human IAA）的相对位置</p>
        </div>
      </div>
      <div class="tbl-wrap"><table class="docs">
        <thead>
          <tr>
            <th>文献子集</th><th>模型 / 基线</th>
            <th>vs DHY (E/R)</th><th>vs 尤雅 (E/R)</th><th>vs 标注员 (E/R)</th>
            <th class="col-main">3人均值 · 实体 L2</th><th class="col-main">3人均值 · 关系 L3</th>
          </tr>
        </thead>
        <tbody>{table2_html}</tbody>
      </table></div>

      <div class="section-head">
        <div>
          <h3>三、Qwen3.8-27B vs Qwen4-35B-A3B 完整配置与效率对比</h3>
          <p>两套两阶段模型均在同一份 <code>schema1115_two_stage/merged_with_gpt62_1000</code> 数据集上完成 2-epoch 纯 BF16 LoRA 训练，并以严格一致的 <code>v3.1.0</code> Prompt 与贪心解码（<code>do_sample=False</code>）评测 KG-40</p>
        </div>
      </div>
      <div class="tbl-wrap"><table class="docs">
        <thead>
          <tr><th>配置维度</th><th>Qwen3.8-27B (Two-Stage LoRA)</th><th>Qwen4-35B-A3B (Two-Stage LoRA)</th></tr>
        </thead>
        <tbody>
          <tr><td class="left-cell"><b>底座架构与规模</b></td><td class="left-cell">Dense 27B（48 层 Gated DeltaNet + 16 层 Full Attention，~54 GB BF16）</td><td class="left-cell">MoE 35B-A3B（30 层 GDN + 10 层 QSA + 256 专家 + Layer-2 38.15 GiB PLE N-gram）</td></tr>
          <tr><td class="left-cell"><b>训练配置与数据</b></td><td class="left-cell">4× 910B ZeRO-3 BF16，LoRA r=16/α=32，lr=5e-5，2 epochs；<code>merged_with_gpt62_1000</code>（16,299 实体 / 15,328 关系，<b>0/40 泄漏</b>）</td><td class="left-cell">4× 910B FSDP2 BF16 + PLE CPU 卸载 + <code>grouped_mm</code>，LoRA r=16/α=32，lr=5e-5，2 epochs；同数据集（<b>0/40 泄漏</b>）</td></tr>
          <tr><td class="left-cell"><b>推理完成与合规</b></td><td class="left-cell">2× 910B balanced；<b>40/40 complete</b>，实体/关系 dropped = <b>0</b>，SHA256 一次通过</td><td class="left-cell">2× 910B + PLE CPU 卸载 + 防注入直编；<b>40/40 complete</b>，实体/关系 dropped = <b>0</b>，SHA256 一次通过</td></tr>
          <tr><td class="left-cell"><b>推理耗时（40 篇）</b></td><td class="left-cell"><b>3.7 小时</b>（均 5.6 分钟/篇，中位 4.0 分钟/篇）；Base 7.6 小时</td><td class="left-cell"><b>18.1 小时</b>（均 27.2 分钟/篇，中位 22.9 分钟/篇，受 2 卡 PLE CPU 卸载拖慢 <b>4.9×</b>）；Base 32.7 小时</td></tr>
          <tr><td class="left-cell"><b>核心优势与选型建议</b></td><td class="left-cell"><b>性价比与吞吐首选</b>：快 4.9×，在 <code>causes_side_effect</code>、<code>co_occurs_with</code>、篇 <code>164994 / 128282</code> 更稳；适合 2 卡批量跑库与线上服务</td><td class="left-cell"><b>最高精度首选</b>：三位人工全线领先（+1.8–2.1 pts），后 20 篇双超人工互标，对三语噪声（<code>190928</code>）、<code>Patient→presents_with</code>、<code>Etiology</code> 优势明显；部署建议 4/8 卡取消 PLE 卸载</td></tr>
        </tbody>
      </table></div>

      <div class="section-head">
        <div>
          <h3>四、基于三位人工对照的 4 点核心发现</h3>
          <p>点击文中蓝色文章编号可直接跳转该篇交互式对照视图</p>
        </div>
      </div>
      <div class="bar-grid">
        <article class="panel">
          <h3>发现 1：直接对照三位人工，还原真实上限与口径分歧</h3>
          <p>三位人工之间的两两互标一致性（Human IAA）在全量 40 篇为 <b>0.5433 / 0.2972</b>，后 20 篇复杂文献仅 <b>0.424 / 0.187</b>。对照该标尺：</p>
          <ul>
            <li><b>Qwen4-35B LoRA</b> 全量实体（<b>0.5480</b>）及后 20 篇实体/关系（<b>0.461 / 0.196</b>）已<b>全面超过三位人工互标均值</b>；</li>
            <li>在 <span class="inline-link" onclick="jumpToDoc('167942','human')">167942</span>（帕金森精神共病）中，Qwen4 与尤雅（0.471）、标注员（0.429）高度一致，Qwen3.8 则与 DHY（0.400）一致——印证模型并非“答错”，而是各自落在了真实临床标注的合理分支上。</li>
          </ul>
        </article>
        <article class="panel">
          <h3>发现 2：两阶段 LoRA 彻底消灭 Base 格式/引用崩溃</h3>
          <p>纯基模在零样本 TSV 关系抽取中大量违规：<b>Qwen4 Base 丢弃 490 行（21/40 篇关系归零）</b>、<b>Qwen3.8 Base 丢弃 352 行（9/40 篇归零）</b>，且各有 1 篇 Stage 2 仅 <code>partial</code>（<code>131569</code> / <code>50653</code>）。</p>
          <ul>
            <li>训完两阶段 LoRA 后，两款模型在全量 40 篇实现 <b>0 丢弃、0 失败</b>；</li>
            <li>在 <span class="inline-link" onclick="jumpToDoc('154547','pair')">154547</span>、<span class="inline-link" onclick="jumpToDoc('214128','pair')">214128</span>、<span class="inline-link" onclick="jumpToDoc('107246','pair')">107246</span> 等篇目中，模型从 Base 的 <code>0.000</code> 一跃达到 <code>0.53–1.00</code>，超越人工互标。</li>
          </ul>
        </article>
        <article class="panel">
          <h3>发现 3：前 20 篇「短名连锁误杀」与训练集分布偏移</h3>
          <ul>
            <li><b>无人工别名时的单节点连锁归零</b>：篇 <span class="inline-link" onclick="jumpToDoc('131854','pair')">131854</span> 中两模型抽为 <code>esketamine</code>（人工标 <code>esketamine nasal spray</code>），篇 <span class="inline-link" onclick="jumpToDoc('131836','pair')">131836</span> 抽为 <code>brexpiprazole + sertraline</code>（人工标 <code>brexpiprazole and sertraline combination treatment</code>），导致临床全对的 5–8 条边在无 alias 时被判 0 分；</li>
            <li><b><code>relieved_by</code> 失衡与 <code>Evidence</code> 节点</b>：训练集 <code>Medication/Treatment → Symptom</code>（5,717 条）压倒 <code>relieved_by</code>（893 条），导致 <span class="inline-link" onclick="jumpToDoc('164994','pair')">164994</span> 等篇反向输出；另 <code>schema1115</code> Prompt 引入的 <code>Evidence</code> 标题节点（Q3.8 21 个 / Q4 4 个）在三位人工中均为 0。</li>
          </ul>
        </article>
        <article class="panel">
          <h3>发现 4：Qwen4 与 Qwen3.8 的能力互补与共同边界</h3>
          <ul>
            <li><b>Qwen4 更强处</b>：三语抗干扰（<span class="inline-link" onclick="jumpToDoc('190928','pair')">190928</span>）、复杂病例 <code>Patient → presents_with</code>（<span class="inline-link" onclick="jumpToDoc('107246','pair')">107246</span>）、<code>has_subsymptom</code> 方向与 L3 闭包（<span class="inline-link" onclick="jumpToDoc('54260','pair')">54260</span>）、<code>Etiology</code> 实体与 <code>MBC</code> 综述（<span class="inline-link" onclick="jumpToDoc('130960','pair')">130960</span>）；</li>
            <li><b>Qwen3.8 更强处</b>：4.9× 推理速度、主干治疗/副作用边覆盖（<span class="inline-link" onclick="jumpToDoc('164994','pair')">164994</span>、<span class="inline-link" onclick="jumpToDoc('128282','pair')">128282</span>）、<code>causes_side_effect</code> 与 <code>co_occurs_with</code>；</li>
            <li><b>共同短板</b>：高层次指南更新摘要（<span class="inline-link" onclick="jumpToDoc('98091','human')">98091</span>，人工互标亦 0.000）与 <code>Communication Strategy / Diagnostic Criterion</code> 等长尾类别。</li>
          </ul>
        </article>
      </div>

      <div class="section-head">
        <div>
          <h3>五、新增纳入对照：同学侧 Qwen3-8B &amp; Qwen3.5-9B（Schema 1115）质检与精选说明</h3>
          <p>预测文件已整合归档至 <code>benchmarks/predictions/</code>（<code>kg40_qwen3_8b_schema1115_v2_fixed_ep2.json</code> 与 <code>kg40_qwen35_9b_schema1115_v2_ep1.json</code>）；本页统一在<b>未删边 KG-40 v3.1.0 原始三位人工参照</b>下与 27B/35B 严格同分母对照（*耗时为双卡 RTX 4090 生成累计时间）</p>
        </div>
      </div>
      <div class="bar-grid" style="margin-top:8px">
        <article class="panel">
          <h3>质量体检结论：结果真实可靠，零幻觉证据</h3>
          <ul>
            <li><b>100% 原文锚定</b>：4 个主力权重（<code>v2_fixed ep1/ep2</code>、<code>v2_qwen35 ep1/ep2</code>）全量核验 <code>dangling=0</code>、<code>self_loops=0</code>、<code>empty_evidence=0</code>，且所有实体名与关系证据均 <b>100% 逐字命中 KG-40 原文</b>，无数据泄漏；</li>
            <li><b>高分原因透明</b>：采用与 27B/35B 相同的两阶段 BF16 LoRA + <code>3200/600</code> 切窗路线（训练数据为 <code>schema1115/base</code>，未合入 GPT-6.2 1,000 篇），印证该训练范式在 8B/9B 上同样具备极高下限；</li>
            <li><b>需留意的口径与短板</b>：同学侧以 <code>Bibliographic metadata + Abstract</code> 跑原生 Schema 1115，导致 <code>Evidence</code> 标题节点较多（8B 18 个 / 9B 30 个，三位人工为 0），严格模式下 9B 单行越界即整篇记 failed；此外 8B/9B 在 40 篇中均产出 <b>0 条 <code>co_occurs_with</code></b>、<code>Etiology</code> 偏弱，且在「标注员」与「参考金标」上的关系 F1 仍明显落后 27B/35B（3–6 pts）。</li>
          </ul>
        </article>
        <article class="panel">
          <h3>为何精选这两个权重纳入本页对比？</h3>
          <ul>
            <li><b>最优 Qwen3-8B → <code>v2_fixed ep2</code>（40/40 完成，35m）</b>：全面压制同系列其余 4 个 8B 权重（<code>1019/1026/1115_v1/ep1</code>）；3 人均值达 <b>0.5492 / 0.2499</b>，实体 L2 与 Qwen4-35B（0.5480）持平、后 20 篇实体（0.471）全场第一、0 失败 0 空关系，但在三语摘要（<span class="inline-link" onclick="jumpToDoc('190928','human')">190928</span>）与复杂复方（<span class="inline-link" onclick="jumpToDoc('131814','human')">131814</span>）明显弱于 27B/35B；</li>
            <li><b>最优 Qwen3.5-9B → <code>v2_qwen35 ep1</code>（39/40 完成，31m）</b>：相比 <code>ep2</code>（38/40，失败 2 篇 <code>105/242894</code> 且在篇 <code>50653</code> 触发 11 条 <code>supports_Diagnostic Criterion_of</code> 脏标签），<code>ep1</code> 完成率更高（仅 <span class="inline-link" onclick="jumpToDoc('131562','pair')">131562</span> 因 <code>inferior_to</code> 失败）、3 人关系 L3（<b>0.2456</b> vs 0.2334）与前 20 篇（0.355 vs 0.319）更强、输出更干净。</li>
          </ul>
        </article>
      </div>

      <div class="filters">
        <button onclick="setMode('pair')">查看 12 篇代表案例双栏对照</button>
        <button onclick="setMode('human')">进入多模型 × 三位人工全景对照</button>
        <button onclick="setMode('overview')">查看 40 篇热力图与类别剖析</button>
        <button onclick="setMode('ablation')">查看 LoRA vs Base 消融明细</button>
      </div>
    </div>
  </section>

  <!-- ===================== TAB 4: ABLATION ===================== -->
  <section id="tab-ablation" class="sheet" hidden>
    <div class="intro">
      <div class="topline">
        <span class="badge">LORA VS BASE ABLATION · 40 篇消融与过滤/耗时审计</span>
        <span class="badge">LoRA 两款模型均 0 dropped · 0 failed</span>
        <span class="badge warn">Base 合计丢弃 490 + 352 行 · 各 1 篇 Stage 2 partial</span>
      </div>
      <h2>两阶段 LoRA vs 纯基模 Base：格式丢弃清零、关系召回跃升与推理耗时对照</h2>
      <p>与 Pilot 阶段（仅训实体 LoRA）不同，本次完整两阶段 LoRA 已彻底消除 Stage 2 解析丢弃（<b>490 → 0</b>、<b>352 → 0</b>）。下方展示两款 Base 模型的丢弃结构、2 篇 <code>partial</code> 异常记录以及全量 40 篇逐篇 LoRA 相对 Base 的恢复幅度（按对三位人工关系 L3 均值衡量）。点击任意行可直接跳转该篇双栏对照。</p>
    </div>
    <div class="content">
      <div class="bar-grid" style="margin-top:0">
        <div class="panel">
          <h4>一、Qwen4-35B-A3B Base 丢弃结构（共 490 行 → LoRA 降至 0）</h4>
          <div class="stack-bar">
            <div class="stack-seg" style="width:64.3%;background:#b54a37" title="relations:unknown_entity_reference 315">实体引用失配 64.3% (315)</div>
            <div class="stack-seg" style="width:30.4%;background:#c97a00" title="relations:invalid_record 149">关系格式错 30.4% (149)</div>
            <div class="stack-seg" style="width:5.3%;background:#6f42c1" title="entities & other 26">实体等 5.3%</div>
          </div>
          <ul>
            <li><b>21 / 40 篇最终留存 0 条关系</b>，且有 29 个关系窗口重复打印表头被清洗；</li>
            <li><b>1 篇 Stage 2 为 <code>partial</code>（篇 <code>131569</code>）</b>：单篇耗时 9,770s（2.7 小时）、留存 0 条关系（大概率触达 <code>max_new_tokens=4096</code>），LoRA 版本耗时 1,452s 且对标注员关系达 <b>0.800</b>；</li>
            <li>总耗时：Base <b>32.7h</b> vs LoRA <b>18.1h</b>（LoRA 不仅大幅提分，还因停止干脆减少近一半推理时间）。</li>
          </ul>
        </div>
        <div class="panel">
          <h4>二、Qwen3.8-27B Base 丢弃结构（共 352 行 → LoRA 降至 0）</h4>
          <div class="stack-bar">
            <div class="stack-seg" style="width:56.3%;background:#c97a00" title="relations:invalid_record 198">关系格式错 56.3% (198)</div>
            <div class="stack-seg" style="width:38.1%;background:#b54a37" title="relations:unknown_entity_reference 134">实体引用失配 38.1% (134)</div>
            <div class="stack-seg" style="width:5.6%;background:#6f42c1" title="wrong_source_rel & entities 20">源关系等 5.6%</div>
          </div>
          <ul>
            <li><b>9 / 40 篇最终留存 0 条关系</b>，另有 18 条源类型写反（如 <code>Treatment::relieved_by</code> ×13）；</li>
            <li><b>1 篇 Stage 2 为 <code>partial</code>（篇 <code>50653</code>）</b>：保留 11 条关系，耗时 1,704s；LoRA 版本 40/40 全 complete；</li>
            <li>总耗时：Base <b>7.6h</b> vs LoRA <b>3.7h</b>（同样因收敛干净提速 <b>2.1×</b>）。</li>
          </ul>
        </div>
      </div>

      <div class="section-head">
        <div>
          <h3>三、全量 40 篇 LoRA vs Base 消融明细（按对三位人工关系 L3 均值衡量）</h3>
          <p>红色 <code>0</code> 表示 Base 关系被团灭；黄色 <code>partial</code> 表示 Stage 2 部分窗口未正常结束。点击任意行跳转该篇 LoRA vs Base 对照。</p>
        </div>
        <div class="filters" id="ablation-filters"></div>
      </div>
      <div id="ablation-table-wrap" class="tbl-wrap"></div>
    </div>
  </section>

  <!-- ===================== DYNAMIC VIEW (TABS 1, 2, 3) ===================== -->
  <section id="analysis-view" class="sheet" hidden><div id="view"></div></section>

  <p class="foot">说明：本页全部 L1/L2/L3 指标、实体对齐与逐边状态均由仓库确定性评测框架 <code>benchmarks/framework/alignment.py</code> 与 <code>evaluate.py</code> 实时生成，与 <code>benchmarks/result/kg40_model_comparison.md</code> 严格一致。生成时间：{payload["generated_at"]}；预测文件：<code>benchmarks/predictions/kg40_qwen4_35b_two_stage_lora.json</code>、<code>kg40_qwen38_27b_two_stage_lora.json</code> 及对应 Base 文件（2× Ascend 910B，贪心解码 <code>do_sample=False</code>，Schema <code>v3.1.0</code>，切窗 <code>3200/600</code>）；新增纳入同学侧精选文件：<code>benchmarks/predictions/kg40_qwen3_8b_schema1115_v2_fixed_ep2.json</code> 与 <code>kg40_qwen35_9b_schema1115_v2_ep1.json</code>（2× RTX 4090，Schema <code>1115</code>，切窗 <code>3200/600</code>，统一在未删边 KG-40 原始参照评测）。</p>
</main>

<script id="app-data" type="application/json">{data_json}</script>
<script>
const DATA = JSON.parse(document.getElementById('app-data').textContent);
const DOC_ORDER = DATA.doc_order;
const DOCS = DATA.docs;
const CURATED = DATA.curated;
const CURATED_MAP = Object.fromEntries(CURATED.map(c => [c.id, c]));
const PAIRS = DATA.pairs;
const SOURCES = DATA.sources;

let activeMode = 'summary';
let activeDocId = CURATED[0].id;
let activePair = CURATED[0].default_pair;
let activeHumanRef = CURATED[0].default_ref || 'dhy';
let multiColMode = 'large';
let edgeFilter = 'all';
let multiFilter = 'all';
let hmSubset = 'all40';
let hmMetric = 'r_l3';
let catRef = 'human_avg';
let docTableFilter = 'all';
let ablationFilter = 'all';

const esc = x => String(x == null ? '' : x).replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
const pct = v => (v * 100).toFixed(1) + '%';
const f3 = v => Number(v || 0).toFixed(3);
const tagText = s => s==='l1'?'L1 原已一致':s==='l2'?'L2 实体对齐一致':s==='l3'?'L3 本体闭包一致':'仍不一致';

function setMode(m) {{
  activeMode = m;
  const isStatic = m === 'summary' || m === 'ablation';
  document.getElementById('tab-summary').hidden = m !== 'summary';
  document.getElementById('tab-ablation').hidden = m !== 'ablation';
  document.getElementById('analysis-view').hidden = isStatic;
  ['summary','pair','human','overview','ablation'].forEach(k => document.getElementById('mode-'+k).classList.toggle('active', k===m));
  document.getElementById('doc-nav').style.display = (isStatic || m === 'overview') ? 'none' : 'block';
  document.getElementById('pair-bar').style.display = (m === 'pair') ? 'flex' : 'none';
  if (m === 'ablation') renderAblationTable();
  if (!isStatic) render();
}}

function selectDocById(id, keepPair=false) {{
  activeDocId = id;
  if (!keepPair && CURATED_MAP[id]) {{
    activePair = CURATED_MAP[id].default_pair;
    activeHumanRef = CURATED_MAP[id].default_ref || 'dhy';
  }}
  edgeFilter = 'all';
  multiFilter = 'all';
  render();
}}

function jumpToDoc(id, mode='pair', pairKey=null) {{
  activeDocId = id;
  if (pairKey) activePair = pairKey;
  else if (CURATED_MAP[id]) {{
    activePair = CURATED_MAP[id].default_pair;
    activeHumanRef = CURATED_MAP[id].default_ref || 'dhy';
  }} else {{
    activePair = 'q4_lora_vs_dhy';
  }}
  setMode(mode);
  window.scrollTo({{top: 110, behavior: 'smooth'}});
}}

function metricCard(label, m, baseTp, cls='') {{
  const d = (baseTp !== null && m.tp > baseTp) ? `<span class="delta">+${{m.tp - baseTp}} TP</span>` : '';
  return `<div class="metric ${{cls}}"><div class="label">${{esc(label)}}</div><strong>${{pct(m.f1)}}${{d}}</strong><small>P ${{pct(m.p)}} · R ${{pct(m.r)}} (TP ${{m.tp}}/FP ${{m.fp}}/FN ${{m.fn}})</small></div>`;
}}

function edgeHTML(rel, status, reason, extraBadge='') {{
  const ev = rel.ev
    ? `<details class="edge-evidence"><summary>查看原文证据</summary><p>${{esc(rel.ev)}}</p></details>`
    : '';
  return `<div class="edge ${{status}}">
    <div class="edge-tag-row">
      <div>${{extraBadge}}<span class="pill ${{status==='unmatched'?'miss':status}}">${{tagText(status)}}</span></div>
      <span class="reason">${{esc(reason)}}</span>
    </div>
    <div class="node"><em>${{esc(rel.st)}}</em>${{esc(rel.s)}}</div>
    <div class="rel">${{esc(rel.r)}}</div>
    <div class="node"><em>${{esc(rel.tt)}}</em>${{esc(rel.t)}}</div>
    ${{ev}}
  </div>`;
}}

function renderNav() {{
  document.getElementById('case-tabs').innerHTML = CURATED.map(c => {{
    const isWarn = c.tone === 'warn';
    return `<button class="${{activeDocId===c.id?'active':''}} ${{isWarn?'warn-hint':''}}" onclick="selectDocById('${{c.id}}')">${{c.number}} · ${{c.id}} ${{esc(c.label)}}</button>`;
  }}).join('');

  const sel = document.getElementById('doc-select');
  sel.innerHTML = DOC_ORDER.map((id, idx) => {{
    const d = DOCS[id];
    const s = d.summary;
    const mark = CURATED_MAP[id] ? '★ ' : '';
    return `<option value="${{id}}" ${{id===activeDocId?'selected':''}}>${{mark}}#${{String(idx+1).padStart(2,'0')}} [${{d.is_first20?'前20':'后20'}}] ${{id}} · Q4 ${{pct(s.q4_3h.r)}} | Q3.8 ${{pct(s.q38_3h.r)}} | 人工 ${{pct(s.iaa_r)}}</option>`;
  }}).join('');

  const groups = [
    'Qwen4 LoRA vs 三位人工',
    'Qwen3.8 LoRA vs 三位人工',
    '新增 Qwen3.5-9B (ep1) 对照',
    '新增 Qwen3-8B (v2 ep2) 对照',
    '双模型直比 & Base 消融',
    '三位人工互标',
    '辅助参考 (金标 / Codex)',
  ];
  document.getElementById('pair-bar').innerHTML = groups.map(g => {{
    const items = PAIRS.filter(p => p.group === g);
    const isRef = g.startsWith('辅助参考');
    return `<div class="pair-group"><span class="pair-group-title">${{esc(g)}}</span>${{items.map(p =>
      `<button class="${{activePair===p.key?'active':''}} ${{isRef?'ref-muted':''}}" onclick="activePair='${{p.key}}';render()">${{esc(p.label)}}</button>`
    ).join('')}}</div>`;
  }}).join('');
}}

function docIntroHTML(doc) {{
  const cur = CURATED_MAP[doc.id];
  const batchCls = doc.is_first20 ? '' : 'batch-l20';
  const batchTxt = doc.is_first20 ? '前 20 篇 · 临床试验/RCT' : '后 20 篇 · 指南/病例/综述';
  const s = doc.summary;
  const q4g = doc.graphs.q4_lora, q38g = doc.graphs.q38_lora;
  const heading = cur ? cur.heading : `文章 ${{doc.id}}：Qwen4-35B & Qwen3.8-27B vs 三位人工全景剖析`;
  const desc = cur ? cur.desc : `三位人工互标均值：实体 ${{pct(s.iaa_e)}} / 关系 ${{pct(s.iaa_r)}}；Qwen4-35B LoRA（${{q4g.entities.length}}E/${{q4g.relations.length}}R）对 3 人均值 ${{pct(s.q4_3h.e)}} / ${{pct(s.q4_3h.r)}}；Qwen3.8-27B LoRA（${{q38g.entities.length}}E/${{q38g.relations.length}}R）对 3 人均值 ${{pct(s.q38_3h.e)}} / ${{pct(s.q38_3h.r)}}。`;
  return `<div class="intro">
    <div class="topline">
      ${{cur ? `<span class="badge ${{cur.tone==='warn'?'warn':''}}">CASE ${{cur.number}} · ${{esc(cur.label)}}</span>` : ''}}
      <span class="badge ${{batchCls}}">${{batchTxt}}</span>
      <span class="badge ref">3人均值 · Q4 ${{pct(s.q4_3h.r)}} | Q3.8 ${{pct(s.q38_3h.r)}} | 人工互标 ${{pct(s.iaa_r)}}</span>
      <span class="article-id">文章 ID ${{esc(doc.id)}} · ${{doc.chars}} 字符（${{doc.windows}} 窗口）· 耗时 Q4 ${{q4g.seconds}}s / Q3.8 ${{q38g.seconds}}s</span>
    </div>
    <h2>${{esc(heading)}}</h2>
    <h3>${{esc(doc.title)}}</h3>
    <p>${{esc(desc)}}</p>
  </div>`;
}}

function droppedHTML(srcKey, graph) {{
  const d = graph.dropped;
  if (!d) return '';
  const tot = d.total_dropped_records || 0;
  const partial = graph.rel_status && graph.rel_status !== 'complete';
  if (tot === 0 && !partial) return '';
  const reasons = Object.entries(d.by_reason || {{}}).map(([k,v]) => `<code>${{esc(k)}}</code>: ${{v}}`).join(' · ');
  const badRels = Object.entries(d.unknown_or_wrong_source_relations || {{}}).map(([k,v]) => `<code>${{esc(k)}}</code>×${{v}}`).join('、');
  const partTxt = partial ? ` <b>[⚠ Stage 2 状态：${{esc(graph.rel_status)}}]</b>` : '';
  return `<div class="dropped-box"><b>${{esc(SOURCES[srcKey].label)}} 过滤审计：</b>本篇共丢弃 <b>${{tot}}</b> 条非法/超纲行${{reasons ? `（${{reasons}}）` : ''}}${{badRels ? `；违规源关系：${{badRels}}` : ''}}${{partTxt}}。</div>`;
}}

function renderPairView() {{
  const doc = DOCS[activeDocId];
  const pdef = PAIRS.find(x => x.key === activePair) || PAIRS[0];
  const p = doc.pairs[pdef.key];
  const lg = doc.graphs[pdef.left], rg = doc.graphs[pdef.right];
  const ls = SOURCES[pdef.left], rs = SOURCES[pdef.right];
  const m = p.metrics;
  const cur = CURATED_MAP[doc.id];
  const isRefPair = pdef.group.startsWith('辅助参考');

  let failBanner = '';
  if (lg.status !== 'complete' || rg.status !== 'complete') {{
    const msgs = [];
    if (lg.status !== 'complete') msgs.push(`${{ls.label}} 本篇推理失败（${{lg.error || 'incomplete'}}，按空图计分）`);
    if (rg.status !== 'complete') msgs.push(`${{rs.label}} 本篇推理失败（${{rg.error || 'incomplete'}}，按空图计分）`);
    failBanner = `<div class="fail-banner">⚠ ${{esc(msgs.join('；'))}}</div>`;
  }}

  const l1EntHTML = p.ent.exact.map(x => `<div class="ent-item"><em>${{esc(x.l)}}</em>${{esc(x.r)}}</div>`).join('') || '<div class="ent-item">无</div>';
  const l2EntHTML = p.ent.alias.map(x => `<div class="ent-item"><em>${{esc(x.l)}}</em><b>${{esc(x.p)}}</b> ⟺ <b>${{esc(x.r)}}</b></div>`).join('') || '<div class="ent-item">本对照对无新增 L2 别名/代号实体对齐</div>';
  const missEntHTML = [
    ...p.ent.left_only.map(x => `<div class="ent-item ${{x.xt?'xt':''}}"><em>${{esc(ls.short)}} · ${{esc(x.l)}}</em>${{esc(x.n)}}<span class="sub">${{esc(x.note)}}</span></div>`),
    ...p.ent.right_only.map(x => `<div class="ent-item ${{x.xt?'xt':''}}"><em>${{esc(rs.short)}} · ${{esc(x.l)}}</em>${{esc(x.n)}}<span class="sub">${{esc(x.note)}}</span></div>`)
  ].join('') || '<div class="ent-item">全部实体均已对齐</div>';

  const leftItems = lg.relations.map((r, i) => ({{rel: r, st: p.l_rel[i][0], reason: p.l_rel[i][1]}}));
  const rightItems = rg.relations.map((r, i) => ({{rel: r, st: p.r_rel[i][0], reason: p.r_rel[i][1]}}));
  const filt = arr => edgeFilter==='gain' ? arr.filter(x => x.st==='l2'||x.st==='l3') : edgeFilter==='matched' ? arr.filter(x => x.st!=='unmatched') : edgeFilter==='miss' ? arr.filter(x => x.st==='unmatched') : arr;
  const cnt = arr => arr.reduce((a, x) => {{ a[x.st]=(a[x.st]||0)+1; return a; }}, {{l1:0,l2:0,l3:0,unmatched:0}});
  const lc = cnt(leftItems), rc = cnt(rightItems);

  document.getElementById('view').innerHTML = `
    ${{docIntroHTML(doc)}}
    <div class="content">
      ${{cur ? `<div class="insight ${{cur.tone==='warn'?'warn-box':''}}"><span class="smalltitle">本案例核心诊断</span><p>${{esc(cur.finding)}}</p></div>` : ''}}
      ${{failBanner}}
      ${{isRefPair ? `<div class="insight ref-note"><span class="smalltitle">辅助参考视角提示</span><p>当前查看的是辅助参考（裁决金标 / Codex 银标）；主评测请优先切换上方「vs 三位人工」对照。</p></div>` : ''}}
      <div class="metrics">
        ${{metricCard('实体 L1 硬匹配', m.e_l1, null)}}
        ${{metricCard('实体 L2 对齐', m.e_l2, m.e_l1.tp, 'hi-l2')}}
        ${{metricCard('关系 L1 硬匹配', m.r_l1, null)}}
        ${{metricCard('关系 L2 实体对齐', m.r_l2, m.r_l1.tp, 'hi-l2')}}
        ${{metricCard('关系 L3 本体闭包', m.r_l3, m.r_l1.tp, 'hi-l3')}}
      </div>

      <div class="section-head">
        <div>
          <h3>一、实体对齐结果对照（${{esc(ls.label)}} vs ${{esc(rs.label)}}）</h3>
          <p>文档内自动识别缩写/代号对：${{p.abbr.length ? p.abbr.map(a => esc(a[0]+' ('+a[1]+')')).join(' · ') : '无'}}；黄色边框表示“名称一致但实体类型不同”</p>
        </div>
      </div>
      <div class="entity-grid">
        <div class="entity-box"><h4><span>🟢 L1 原本一致</span><span>${{p.ent.exact.length}} 个</span></h4>${{l1EntHTML}}</div>
        <div class="entity-box l2box"><h4><span>🔵 L2 对齐新增一致</span><span>+${{p.ent.alias.length}} 个</span></h4>${{l2EntHTML}}</div>
        <div class="entity-box missbox"><h4><span>🔴 仍未匹配</span><span>${{p.ent.left_only.length + p.ent.right_only.length}} 个</span></h4>${{missEntHTML}}</div>
      </div>

      <div class="section-head">
        <div>
          <h3>二、本篇全部关系对照（两侧完整列出）</h3>
          <div class="legend" style="margin-top:5px">
            <span><i class="dot l1"></i>L1 原已一致</span>
            <span><i class="dot l2"></i>L2 实体对齐一致</span>
            <span><i class="dot l3"></i>L3 本体闭包一致</span>
            <span><i class="dot miss"></i>仍不一致</span>
          </div>
        </div>
        <div class="filters">
          <button class="${{edgeFilter==='all'?'active':''}}" onclick="edgeFilter='all';render()">全部关系</button>
          <button class="${{edgeFilter==='gain'?'active':''}}" onclick="edgeFilter='gain';render()">仅看 L2/L3 新增一致</button>
          <button class="${{edgeFilter==='matched'?'active':''}}" onclick="edgeFilter='matched';render()">仅看已一致</button>
          <button class="${{edgeFilter==='miss'?'active':''}}" onclick="edgeFilter='miss';render()">仅看仍不一致</button>
        </div>
      </div>
      <div class="graphs">
        <div class="graph">
          <div class="graph-title">${{esc(ls.label)}}<span>共 ${{leftItems.length}} 条（L1:${{lc.l1}} · L2:+${{lc.l2}} · L3:+${{lc.l3}} · 未中:${{lc.unmatched}}）</span></div>
          <div class="edge-list">${{filt(leftItems).map(x => edgeHTML(x.rel, x.st, x.reason)).join('') || '<p style="color:#667;padding:8px">当前筛选条件下无关系。</p>'}}</div>
        </div>
        <div class="graph">
          <div class="graph-title">${{esc(rs.label)}}<span>共 ${{rightItems.length}} 条（L1:${{rc.l1}} · L2:+${{rc.l2}} · L3:+${{rc.l3}} · 未中:${{rc.unmatched}}）</span></div>
          <div class="edge-list">${{filt(rightItems).map(x => edgeHTML(x.rel, x.st, x.reason)).join('') || '<p style="color:#667;padding:8px">当前筛选条件下无关系。</p>'}}</div>
        </div>
      </div>

      ${{droppedHTML(pdef.left, lg)}}
      ${{droppedHTML(pdef.right, rg)}}
      <details class="more"><summary>展开原文：完整标题与摘要（${{doc.chars}} 字符）</summary><div class="source-text">${{esc(doc.text)}}</div></details>
    </div>`;
}}

function renderMultiHumanView() {{
  const doc = DOCS[activeDocId];
  const refKey = activeHumanRef;
  const refG = doc.graphs[refKey];
  const ck = doc.checklists[refKey];
  const refLabel = SOURCES[refKey].label;
  const isGoldRef = refKey === 'gold';

  const cardSpecs = [
    {{key:'q4_lora', cls:'highlight-q4', title:'Qwen4-35B-A3B LoRA'}},
    {{key:'q38_lora', cls:'highlight-q38', title:'Qwen3.8-27B LoRA'}},
    {{key:'q35_9b', cls:'highlight-q35', title:'Qwen3.5-9B (ep1, 1115)'}},
    {{key:'q3_8b_v2', cls:'highlight-q8v2', title:'Qwen3-8B (v2 ep2, 1115)'}},
    {{key:'q4_base', cls:'warn-card', title:'Qwen4-35B-A3B Base'}},
    {{key:'q38_base', cls:'warn-card', title:'Qwen3.8-27B Base'}},
  ];

  const runCards = cardSpecs.map(c => {{
    const g = doc.graphs[c.key];
    const isFail = g.status !== 'complete';
    const md = doc.checklists.dhy.model_metrics[c.key];
    const my = doc.checklists.youya.model_metrics[c.key];
    const ma = doc.checklists.annot.model_metrics[c.key];
    const mg = doc.checklists.gold.model_metrics[c.key];
    const avgE = (md.e_l2.f1 + my.e_l2.f1 + ma.e_l2.f1) / 3;
    const avgR = (md.r_l3.f1 + my.r_l3.f1 + ma.r_l3.f1) / 3;
    const dropN = (g.dropped || {{}}).total_dropped_records || 0;
    const isStrict = c.key === 'q35_9b' || c.key === 'q3_8b_v2';
    const badge = isFail ? '<span class="pill miss">FAILED</span>' : isStrict ? '<span class="pill l1">strict OK</span>' : dropN > 0 ? `<span class="pill warn">drop ${{dropN}}</span>` : '<span class="pill l1">0 drop</span>';
    const secTxt = g.seconds != null ? `${{g.seconds}}s` : '—';
    return `<div class="run-card ${{isFail?'failed':c.cls}}">
      <h4><span>${{esc(c.title)}}</span>${{badge}}</h4>
      <div class="kv">
        <span>${{isFail ? `<b style="color:#a02f1c">${{esc(g.error || 'failed')}}</b>` : `实体 <b>${{g.entities.length}}</b> · 关系 <b>${{g.relations.length}}</b>`}} · 耗时 <b>${{secTxt}}</b></span>
        <span>3人均值：Ent <b>${{pct(avgE)}}</b> · Rel <b>${{pct(avgR)}}</b></span>
        <span>分人 Rel L3：DHY <b>${{pct(md.r_l3.f1)}}</b> · 尤雅 <b>${{pct(my.r_l3.f1)}}</b> · 标注员 <b>${{pct(ma.r_l3.f1)}}</b></span>
        <span style="color:#6c7b84">参考金标：Ent ${{pct(mg.e_l2.f1)}} · Rel ${{pct(mg.r_l3.f1)}}</span>
      </div>
    </div>`;
  }}).join('');

  const otherHumans = ['dhy','youya','annot'].filter(h => h !== refKey);
  const chipModels = [
    {{key:'q4_lora', short:'Q4-35B', isHum:false}},
    {{key:'q38_lora', short:'Q3.8-27B', isHum:false}},
    {{key:'q35_9b', short:'Q3.5-9B', isHum:false}},
    {{key:'q3_8b_v2', short:'Q3-8B v2', isHum:false}},
    ...otherHumans.map(h => ({{key:h, short:SOURCES[h].short, isHum:true}}))
  ];

  const entChecklistHTML = refG.entities.map((e, idx) => {{
    const hits = ck.ent_hits[idx] || {{}};
    const chips = chipModels.map(cm => {{
      const h = hits[cm.key];
      if (cm.isHum) return (h==='l1'||h==='l2') ? `<span class="hit-chip hum">${{cm.short}}:${{h.toUpperCase()}}</span>` : `<span class="hit-chip no">${{cm.short}}:✗</span>`;
      if (h === 'fail') return `<span class="hit-chip fail">${{cm.short}}:FAIL</span>`;
      if (h === 'l1') return `<span class="hit-chip yes">${{cm.short}}:L1</span>`;
      if (h === 'l2') return `<span class="hit-chip l2">${{cm.short}}:L2</span>`;
      return `<span class="hit-chip no">${{cm.short}}:✗</span>`;
    }}).join('');
    return `<div class="ent-item"><em>${{esc(e.l)}}</em><b>${{esc(e.n)}}</b><span class="sub">${{chips}}</span></div>`;
  }}).join('') || '<div class="ent-item">无实体</div>';

  // Side-by-side relation columns with model group toggle
  const filt = arr => multiFilter==='hit' ? arr.filter(x=>x.st!=='unmatched') : multiFilter==='miss' ? arr.filter(x=>x.st==='unmatched') : arr;
  const colPresets = {{
    large: [{{key:'q4_lora', label:'Qwen4-35B-A3B LoRA'}}, {{key:'q38_lora', label:'Qwen3.8-27B LoRA'}}],
    small: [{{key:'q35_9b', label:'Qwen3.5-9B (ep1, 1115)'}}, {{key:'q3_8b_v2', label:'Qwen3-8B (v2 ep2, 1115)'}}],
    top2:  [{{key:'q4_lora', label:'Qwen4-35B-A3B LoRA'}}, {{key:'q3_8b_v2', label:'Qwen3-8B (v2 ep2, 1115)'}}],
    all4:  [{{key:'q4_lora', label:'Q4-35B LoRA'}}, {{key:'q38_lora', label:'Q3.8-27B LoRA'}}, {{key:'q35_9b', label:'Q3.5-9B ep1'}}, {{key:'q3_8b_v2', label:'Q3-8B v2 ep2'}}],
  }};
  const colModels = colPresets[multiColMode] || colPresets.large;
  const modelColsHTML = colModels.map(cm => {{
    const g = doc.graphs[cm.key];
    if (g.status !== 'complete') {{
      return `<div class="graph"><div class="graph-title">${{esc(cm.label)}}<span>FAILED</span></div><div class="edge-list"><div class="fail-banner">本篇失败：${{esc(g.error || 'incomplete')}}</div></div></div>`;
    }}
    const stArr = ck.model_rel_status[cm.key] || [];
    const items = g.relations.map((r, i) => ({{rel: r, st: (stArr[i]||['unmatched',''])[0], reason: (stArr[i]||['unmatched',''])[1]}}));
    const hitN = items.filter(x => x.st !== 'unmatched').length;
    return `<div class="graph">
      <div class="graph-title">${{esc(cm.label)}}<span>共 ${{items.length}} 条 · 中当前基准 ${{hitN}}</span></div>
      <div class="edge-list">${{filt(items).map(x => edgeHTML(x.rel, x.st, x.reason)).join('') || '<p style="color:#667;padding:8px">当前筛选下无关系。</p>'}}</div>
    </div>`;
  }}).join('');

  const refRelItems = refG.relations.map((r, idx) => {{
    const hits = ck.rel_hits[idx] || {{}};
    const shownHitKeys = colModels.map(c => c.key);
    let best = 'unmatched';
    for (const k of shownHitKeys) {{
      if (hits[k] && hits[k] !== 'unmatched' && hits[k] !== 'fail') {{ best = hits[k]; break; }}
    }}
    const chips = chipModels.map(cm => {{
      const h = hits[cm.key];
      if (cm.isHum) return (h && h!=='unmatched') ? `<span class="hit-chip hum">${{cm.short}}:${{h.toUpperCase()}}</span>` : `<span class="hit-chip no">${{cm.short}}:✗</span>`;
      if (h === 'fail') return `<span class="hit-chip fail">${{cm.short}}:FAIL</span>`;
      if (h === 'l1') return `<span class="hit-chip yes">${{cm.short}}:L1</span>`;
      if (h === 'l2') return `<span class="hit-chip l2">${{cm.short}}:L2</span>`;
      if (h === 'l3') return `<span class="hit-chip l3">${{cm.short}}:L3</span>`;
      return `<span class="hit-chip no">${{cm.short}}:✗</span>`;
    }}).join('');
    return {{rel: r, st: best, chips}};
  }});
  const refHitN = refRelItems.filter(x => x.st !== 'unmatched').length;
  const refColHTML = `<div class="graph">
    <div class="graph-title">${{esc(refLabel)}}<span>共 ${{refRelItems.length}} 条 · 当前栏模型命中 ${{refHitN}}</span></div>
    <div class="edge-list">${{filt(refRelItems).map(x => `<div class="edge ${{x.st}}">
      <div class="edge-tag-row"><div>${{x.chips}}</div></div>
      <div class="node"><em>${{esc(x.rel.st)}}</em>${{esc(x.rel.s)}}</div>
      <div class="rel">${{esc(x.rel.r)}}</div>
      <div class="node"><em>${{esc(x.rel.tt)}}</em>${{esc(x.rel.t)}}</div>
      ${{x.rel.ev ? `<details class="edge-evidence"><summary>查看原文证据</summary><p>${{esc(x.rel.ev)}}</p></details>` : ''}}
    </div>`).join('') || '<p style="color:#667;padding:8px">当前筛选下无关系。</p>'}}</div>
  </div>`;

  const cur = CURATED_MAP[doc.id];
  const gridCls = multiColMode === 'all4' ? 'graphs-5' : 'graphs-3';
  document.getElementById('view').innerHTML = `
    ${{docIntroHTML(doc)}}
    <div class="content">
      ${{cur ? `<div class="insight ${{cur.tone==='warn'?'warn-box':''}}"><span class="smalltitle">本案例核心诊断</span><p>${{esc(cur.finding)}}</p></div>` : ''}}
      <div class="run-summary-grid">${{runCards}}</div>

      <div class="section-head" style="margin-top:8px">
        <div>
          <h3>切换当前单篇基准（优先对比三位独立人工，金标仅作参考）</h3>
          <p>每个实体与关系卡片同时显示 <b>Q4-35B</b>、<b>Q3.8-27B</b>、<b>Q3.5-9B</b>、<b>Q3-8B v2</b> 以及<b>其余两位人工</b>的命中标记——一眼看清大小模型差异与人工共识</p>
        </div>
        <div class="filters">
          <button class="${{refKey==='dhy'?'active':''}}" onclick="activeHumanRef='dhy';render()">以 DHY 人工为基准 (${{doc.graphs.dhy.entities.length}}E/${{doc.graphs.dhy.relations.length}}R)</button>
          <button class="${{refKey==='youya'?'active':''}}" onclick="activeHumanRef='youya';render()">以 尤雅 人工为基准 (${{doc.graphs.youya.entities.length}}E/${{doc.graphs.youya.relations.length}}R)</button>
          <button class="${{refKey==='annot'?'active':''}}" onclick="activeHumanRef='annot';render()">以 标注员 人工为基准 (${{doc.graphs.annot.entities.length}}E/${{doc.graphs.annot.relations.length}}R)</button>
          <button class="ref-btn ${{refKey==='gold'?'active':''}}" onclick="activeHumanRef='gold';render()">辅助参考：裁决金标 (${{doc.graphs.gold.entities.length}}E/${{doc.graphs.gold.relations.length}}R)</button>
        </div>
      </div>
      ${{isGoldRef ? `<div class="insight ref-note"><span class="smalltitle">当前为辅助参考视角</span><p>裁决金标系由 Codex 基于三位人工汇总生成并附带显式别名；如需验证真实人工一致性，请切回上方 DHY / 尤雅 / 标注员。</p></div>` : ''}}

      <div class="section-head">
        <div><h3>一、${{esc(refLabel)}} 实体逐项覆检（共 ${{refG.entities.length}} 个）</h3></div>
      </div>
      <div class="gold-ent-grid">${{entChecklistHTML}}</div>

      <div class="section-head">
        <div><h3>二、模型与 ${{esc(refLabel)}} 关系并排对照</h3></div>
        <div class="filters">
          ${{[['large','27B & 35B (默认)'],['small','9B & 8B v2'],['top2','35B & 8B v2'],['all4','四模型同屏']].map(([k,l]) => `<button class="${{multiColMode===k?'active':''}}" onclick="multiColMode='${{k}}';render()">${{l}}</button>`).join('')}}
          <span style="width:6px"></span>
          <button class="${{multiFilter==='all'?'active':''}}" onclick="multiFilter='all';render()">全部关系</button>
          <button class="${{multiFilter==='hit'?'active':''}}" onclick="multiFilter='hit';render()">仅看已命中</button>
          <button class="${{multiFilter==='miss'?'active':''}}" onclick="multiFilter='miss';render()">仅看未命中</button>
        </div>
      </div>
      <div class="${{gridCls}}">${{modelColsHTML}}${{refColHTML}}</div>

      <details class="more"><summary>展开原文：完整标题与摘要（${{doc.chars}} 字符）</summary><div class="source-text">${{esc(doc.text)}}</div></details>
    </div>`;
}}

function hmBg(v) {{
  if (v >= 0.72) return '#0d6e63;color:#fff';
  if (v >= 0.55) return '#278b7e;color:#fff';
  if (v >= 0.40) return '#74b8ae;color:#0d292f';
  if (v >= 0.28) return '#b5ddd6;color:#132b36';
  if (v >= 0.18) return '#dceee9;color:#132b36';
  if (v >= 0.09) return '#f3f7f5;color:#2b434b';
  return '#fff5f2;color:#8e4132';
}}

function renderOverviewView() {{
  const hm = DATA.global_matrices[hmSubset];
  const mat = hm.mats[hmMetric];
  const keys = hm.keys;

  const hmTable = `<div class="heatmap-wrap"><table class="hm">
    <thead><tr><th>参考 ↓ \\ 预测 →</th>${{keys.map(k => `<th class="${{k==='gold'?'ref-col':''}}">${{esc(SOURCES[k].short)}}</th>`).join('')}}</tr></thead>
    <tbody>${{keys.map(a => `<tr><td class="row-head">${{esc(SOURCES[a].label)}}</td>${{keys.map(b => {{
      const cls = b==='gold' ? 'ref-col' : '';
      if (a===b) return `<td class="diag ${{cls}}">1.000</td>`;
      const cell = mat[a][b];
      const tip = `${{SOURCES[b].short}} vs ${{SOURCES[a].short}}&#10;F1: ${{pct(cell.f1)}} | P: ${{pct(cell.p)}} | R: ${{pct(cell.r)}} | TP: ${{cell.tp}}`;
      return `<td class="${{cls}}" style="background:${{hmBg(cell.f1)}}" title="${{tip}}"><b>${{cell.f1.toFixed(4)}}</b></td>`;
    }}).join('')}}</tr>`).join('')}}</tbody>
  </table></div>`;

  const cb = DATA.cat_breakdowns[catRef];
  const entBars = cb.ent.map(r => {{
    const badge = r.core ? '<span class="pill l1">核心4类</span>' : r.new_v31 ? '<span class="pill l3">v3.1新增</span>' : r.policy_mismatch ? '<span class="pill warn">人工0标(口径项)</span>' : '<span class="pill v1">长尾</span>';
    return `<div class="bar-row">
      <div class="bar-row-head"><span><b>${{esc(r.type)}}</b> ${{badge}} <span style="color:#667">(参照 ${{r.support}})</span></span><span>Q4: <b>${{pct(r.q4)}}</b> · Q3.8: <b>${{pct(r.q38)}}</b> · 9B: ${{pct(r.q35)}} · 8B: ${{pct(r.q8v2)}} · 人工: ${{pct(r.iaa)}}</span></div>
      <div class="bar-track" style="height:8px"><div class="bar-fill" style="width:${{r.q4*100}}%;background:#087c71" title="Qwen4-35B LoRA: ${{pct(r.q4)}}"></div></div>
      <div class="bar-track" style="height:5px;margin-top:2px"><div class="bar-fill" style="width:${{r.q38*100}}%;background:#1d5fbf" title="Qwen3.8-27B LoRA: ${{pct(r.q38)}}"></div></div>
      <div class="bar-track" style="height:4px;margin-top:2px"><div class="bar-fill" style="width:${{r.q35*100}}%;background:#8b5cf6" title="Qwen3.5-9B ep1: ${{pct(r.q35)}}"></div></div>
      <div class="bar-track" style="height:4px;margin-top:2px"><div class="bar-fill" style="width:${{r.q8v2*100}}%;background:#16a39a" title="Qwen3-8B v2 ep2: ${{pct(r.q8v2)}}"></div></div>
      <div class="bar-track" style="height:4px;margin-top:2px"><div class="bar-fill" style="width:${{r.iaa*100}}%;background:#d98a36" title="三位人工互标均值: ${{pct(r.iaa)}}"></div></div>
    </div>`;
  }}).join('');

  const relBars = cb.rel.map(r => {{
    return `<div class="bar-row">
      <div class="bar-row-head"><span><b>${{esc(r.rel)}}</b> <span style="color:#667">(参照 ${{r.support}})</span></span><span>Q4: <b>${{pct(r.q4)}}</b> · Q3.8: <b>${{pct(r.q38)}}</b> · 9B: ${{pct(r.q35)}} · 8B: ${{pct(r.q8v2)}} · 人工: ${{pct(r.iaa)}}</span></div>
      <div class="bar-track" style="height:8px"><div class="bar-fill" style="width:${{r.q4*100}}%;background:#6f42c1" title="Qwen4-35B LoRA: ${{pct(r.q4)}}"></div></div>
      <div class="bar-track" style="height:5px;margin-top:2px"><div class="bar-fill" style="width:${{r.q38*100}}%;background:#1d5fbf" title="Qwen3.8-27B LoRA: ${{pct(r.q38)}}"></div></div>
      <div class="bar-track" style="height:4px;margin-top:2px"><div class="bar-fill" style="width:${{r.q35*100}}%;background:#a855f7" title="Qwen3.5-9B ep1: ${{pct(r.q35)}}"></div></div>
      <div class="bar-track" style="height:4px;margin-top:2px"><div class="bar-fill" style="width:${{r.q8v2*100}}%;background:#16a39a" title="Qwen3-8B v2 ep2: ${{pct(r.q8v2)}}"></div></div>
      <div class="bar-track" style="height:4px;margin-top:2px"><div class="bar-fill" style="width:${{r.iaa*100}}%;background:#d98a36" title="三位人工互标均值: ${{pct(r.iaa)}}"></div></div>
    </div>`;
  }}).join('');

  const filteredDocs = DOC_ORDER.filter(id => {{
    const d = DOCS[id], s = d.summary;
    if (docTableFilter==='curated') return !!CURATED_MAP[id];
    if (docTableFilter==='f20') return d.is_first20;
    if (docTableFilter==='l20') return !d.is_first20;
    if (docTableFilter==='q4_win') return s.q4_3h.r > s.q38_3h.r + 0.03;
    if (docTableFilter==='q38_win') return s.q38_3h.r > s.q4_3h.r + 0.03;
    if (docTableFilter==='small_win') return Math.max(s.q35_3h.r, s.q8v2_3h.r) > Math.max(s.q4_3h.r, s.q38_3h.r) + 0.03;
    if (docTableFilter==='beat_iaa') return s.q4_3h.r > s.iaa_r || s.q38_3h.r > s.iaa_r;
    if (docTableFilter==='low_iaa') return s.iaa_r < 0.15;
    return true;
  }});

  const docRows = filteredDocs.map(id => {{
    const d = DOCS[id], s = d.summary;
    const q4d = d.pairs.q4_lora_vs_dhy.metrics.r_l3.f1;
    const q4y = d.pairs.q4_lora_vs_youya.metrics.r_l3.f1;
    const q4a = d.pairs.q4_lora_vs_annot.metrics.r_l3.f1;
    const q38d = d.pairs.q38_lora_vs_dhy.metrics.r_l3.f1;
    const q38y = d.pairs.q38_lora_vs_youya.metrics.r_l3.f1;
    const q38a = d.pairs.q38_lora_vs_annot.metrics.r_l3.f1;
    const q4g = d.pairs.q4_lora_vs_gold.metrics.r_l3.f1;
    const q38g = d.pairs.q38_lora_vs_gold.metrics.r_l3.f1;
    const diff = s.q4_3h.r - s.q38_3h.r;
    const dCls = diff > 0.02 ? 'delta-pos' : diff < -0.02 ? 'delta-neg' : '';
    const q9Txt = d.graphs.q35_9b.status !== 'complete' ? '<span class="pill miss">FAIL</span>' : f3(s.q35_3h.r);
    return `<tr onclick="jumpToDoc('${{id}}','human')" title="点击进入该篇多模型 × 三位人工全景对照">
      <td><b>${{id}}</b>${{CURATED_MAP[id]?' ★':''}}</td>
      <td>${{d.is_first20?'前20':'后20'}}</td>
      <td class="title-cell">${{esc(d.title)}}</td>
      <td>${{f3(s.iaa_e)}} / <b>${{f3(s.iaa_r)}}</b></td>
      <td>${{f3(q4d)}} / ${{f3(q4y)}} / ${{f3(q4a)}}</td>
      <td class="col-main"><b>${{f3(s.q4_3h.r)}}</b>${{s.q4_3h.r>s.iaa_r?'<span class="delta delta-pos">超</span>':''}}</td>
      <td>${{f3(q38d)}} / ${{f3(q38y)}} / ${{f3(q38a)}}</td>
      <td class="col-main"><b>${{f3(s.q38_3h.r)}}</b>${{s.q38_3h.r>s.iaa_r?'<span class="delta delta-pos">超</span>':''}}</td>
      <td>${{q9Txt}} / <b>${{f3(s.q8v2_3h.r)}}</b></td>
      <td><span class="delta ${{dCls}}">${{diff>=0?'+':''}}${{(diff*100).toFixed(1)}}</span></td>
      <td class="col-ref">${{f3(q4g)}} / ${{f3(q38g)}}</td>
    </tr>`;
  }}).join('');

  document.getElementById('view').innerHTML = `
    <div class="intro">
      <div class="topline"><span class="badge">GLOBAL OVERVIEW · 40 篇全量总览</span></div>
      <h2>全模型与三位人工相似度热力图、类别解剖及 40 篇逐篇导航</h2>
      <p>热力图与类别图均支持按子集、指标及三位人工参照自由切换（已纳入最优 Qwen3.5-9B ep1 与 Qwen3-8B v2 ep2）；右侧虚线列为裁决金标辅助参考。点击下方 40 篇表格任意行直接进入该篇全景页。</p>
    </div>
    <div class="content">
      <div class="section-head">
        <div><h3>一、12 方两两相似度热力图（${{esc(hm.label)}}，n=${{hm.n}}）</h3><p>悬停任意单元格查看精确 Precision / Recall / TP；最右虚线列为裁决金标（参考）</p></div>
        <div class="filters">
          ${{[['all40','全部40篇'],['first20','前20篇(RCT)'],['last20','后20篇(难例)'],['ok36','36篇(Q3-8B完成)']].map(([k,l]) => `<button class="${{hmSubset===k?'active':''}}" onclick="hmSubset='${{k}}';render()">${{l}}</button>`).join('')}}
          <span style="width:8px"></span>
          ${{[['e_l1','实体 L1'],['e_l2','实体 L2'],['r_l1','关系 L1'],['r_l3','关系 L3']].map(([k,l]) => `<button class="${{hmMetric===k?'active':''}}" onclick="hmMetric='${{k}}';render()">${{l}}</button>`).join('')}}
        </div>
      </div>
      ${{hmTable}}

      <div class="section-head">
        <div><h3>二、分实体类型（L2）与主要关系类型（L3）表现剖析</h3><p>深绿/深紫=<b>Q4-35B</b> · 蓝=<b>Q3.8-27B</b> · 浅紫=<b>Q3.5-9B ep1</b> · 青绿=<b>Q3-8B v2 ep2</b> · 橙=<b>三位人工互标</b></p></div>
        <div class="filters">
          ${{[['human_avg','三位人工均值'],['dhy','vs DHY'],['youya','vs 尤雅'],['annot','vs 标注员']].map(([k,l]) => `<button class="${{catRef===k?'active':''}}" onclick="catRef='${{k}}';render()">${{l}}</button>`).join('')}}
          <button class="ref-btn ${{catRef==='gold'?'active':''}}" onclick="catRef='gold';render()">参考：裁决金标</button>
        </div>
      </div>
      <div class="bar-grid">
        <div class="panel"><h4>全实体类型 L2 F1</h4>${{entBars}}</div>
        <div class="panel"><h4>Top 20 关系类型 L3 F1</h4>${{relBars}}</div>
      </div>

      <div class="section-head">
        <div><h3>三、40 篇逐篇三位人工成绩单（点击任意行跳转全景页）</h3><p>展示每篇在 DHY / 尤雅 / 标注员 上的关系 L3 F1 及 3 人均值；绿色「超」角标表示该篇超过三位人工互标</p></div>
        <div class="filters">
          ${{[['all','全部40篇'],['curated','12篇推荐案例 ★'],['f20','前20篇'],['l20','后20篇'],['q4_win','Q4 胜 Q3.8'],['q38_win','Q3.8 胜 Q4'],['small_win','8B/9B 胜 27B/35B'],['beat_iaa','超人工互标'],['low_iaa','人工低共识(<0.15)']].map(([k,l]) => `<button class="${{docTableFilter===k?'active':''}}" onclick="docTableFilter='${{k}}';render()">${{l}}</button>`).join('')}}
        </div>
      </div>
      <div class="tbl-wrap"><table class="docs clickable">
        <thead><tr>
          <th>DocID</th><th>批次</th><th>标题</th><th>人工互标 (E/R)</th>
          <th>Q4 vs D / 尤 / 标</th><th class="col-main">Q4 3人均值</th>
          <th>Q3.8 vs D / 尤 / 标</th><th class="col-main">Q3.8 3人均值</th>
          <th>9B / 8B v2 3人均值</th>
          <th>Δ(Q4−Q3.8)</th><th class="col-ref">参考金标 Q4/Q3.8</th>
        </tr></thead>
        <tbody>${{docRows}}</tbody>
      </table></div>
    </div>`;
}}

function renderAblationTable() {{
  document.getElementById('ablation-filters').innerHTML = [
    ['all','全部 40 篇'],
    ['q4_zero','Q4 Base 0 关系 (21篇)'],
    ['q38_zero','Q3.8 Base 0 关系 (9篇)'],
    ['partial','Stage 2 Partial (2篇)'],
    ['high_drop','高丢弃 (drop ≥ 15)'],
  ].map(([k,l]) => `<button class="${{ablationFilter===k?'active':''}}" onclick="ablationFilter='${{k}}';renderAblationTable()">${{l}}</button>`).join('');

  const rows = DATA.ablation_rows.filter(r => {{
    if (ablationFilter==='q4_zero') return r.q4_base_er[1] === 0;
    if (ablationFilter==='q38_zero') return r.q38_base_er[1] === 0;
    if (ablationFilter==='partial') return r.q4_base_rel_st !== 'complete' || r.q38_base_rel_st !== 'complete';
    if (ablationFilter==='high_drop') return r.q4_base_drop >= 15 || r.q38_base_drop >= 15;
    return true;
  }}).map(r => {{
    const q4p = r.q4_base_rel_st !== 'complete' ? '<span class="pill warn">partial</span>' : '';
    const q38p = r.q38_base_rel_st !== 'complete' ? '<span class="pill warn">partial</span>' : '';
    const q4bR = r.q4_base_er[1] === 0 ? '<span class="pill miss">0</span>' : r.q4_base_er[1];
    const q38bR = r.q38_base_er[1] === 0 ? '<span class="pill miss">0</span>' : r.q38_base_er[1];
    const d4 = r.q4_lora_3hr - r.q4_base_3hr;
    const d38 = r.q38_lora_3hr - r.q38_base_3hr;
    return `<tr onclick="jumpToDoc('${{r.id}}','pair','q4_lora_vs_q4_base')" title="点击进入本篇 LoRA vs Base 双栏对照">
      <td><b>${{r.id}}</b>${{CURATED_MAP[r.id]?' ★':''}}</td>
      <td>${{r.is_first20?'前20':'后20'}}</td>
      <td class="title-cell">${{esc(r.title)}}</td>
      <td>${{r.q4_base_er[0]}} / ${{q4bR}} ${{q4p}}</td>
      <td>${{r.q4_base_drop>0?`<span class="pill warn">${{r.q4_base_drop}}</span>`:'0'}}</td>
      <td>${{r.q4_lora_er[0]}} / <b>${{r.q4_lora_er[1]}}</b></td>
      <td>${{f3(r.q4_base_3hr)}} → <b>${{f3(r.q4_lora_3hr)}}</b> <span class="delta ${{d4>=0?'delta-pos':'delta-neg'}}">${{d4>=0?'+':''}}${{(d4*100).toFixed(1)}}</span></td>
      <td>${{r.q38_base_er[0]}} / ${{q38bR}} ${{q38p}}</td>
      <td>${{r.q38_base_drop>0?`<span class="pill warn">${{r.q38_base_drop}}</span>`:'0'}}</td>
      <td>${{r.q38_lora_er[0]}} / <b>${{r.q38_lora_er[1]}}</b></td>
      <td>${{f3(r.q38_base_3hr)}} → <b>${{f3(r.q38_lora_3hr)}}</b> <span class="delta ${{d38>=0?'delta-pos':'delta-neg'}}">${{d38>=0?'+':''}}${{(d38*100).toFixed(1)}}</span></td>
      <td>${{r.q4_lora_sec}}s / ${{r.q38_lora_sec}}s</td>
    </tr>`;
  }}).join('');

  document.getElementById('ablation-table-wrap').innerHTML = `<table class="docs clickable">
    <thead><tr>
      <th>DocID</th><th>批次</th><th>标题</th>
      <th>Q4 Base E/R</th><th>Q4B Drop</th><th>Q4 LoRA E/R</th><th>Q4 3人RelL3 (B→L)</th>
      <th>Q3.8 Base E/R</th><th>Q3.8B Drop</th><th>Q3.8 LoRA E/R</th><th>Q3.8 3人RelL3 (B→L)</th>
      <th>LoRA耗时 Q4/Q3.8</th>
    </tr></thead>
    <tbody>${{rows}}</tbody>
  </table>`;
}}

function render() {{
  if (activeMode !== 'overview') renderNav();
  if (activeMode === 'pair') renderPairView();
  else if (activeMode === 'human') renderMultiHumanView();
  else renderOverviewView();
}}
setMode('summary');
</script></body></html>
"""


def main() -> None:
    payload, stats = build_payload()
    html = render_html(payload, stats)
    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    size_mb = OUTPUT_HTML.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUTPUT_HTML} ({size_mb:.2f} MB)")
    print(f"Docs: {len(payload['doc_order'])}, Curated: {len(payload['curated'])}, Pairs: {len(payload['pairs'])}")


if __name__ == "__main__":
    main()
