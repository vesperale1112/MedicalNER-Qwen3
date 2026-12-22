"""Unit and end-to-end tests for Stage 1.5 entity canonicalization and coreference merging.

Pure Python standard-library ``unittest`` suite (runs cleanly under both
``python3 -m unittest`` and ``pytest`` with no GPU/torch/numpy dependencies).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

from semantic import canonicalize as c
from semantic import protocol as p
from semantic import runtime as r
import run_semantic_pipeline as cli


def _gen_output(text: str, **updates):
    return {
        "completion_text": text,
        "trace": {
            "output_contract": p.CONTRACT,
            "complete": True,
            "eos_observed": True,
            "budget_exhausted": False,
            "deadline_exhausted": False,
            "error": None,
            **updates,
        },
    }


def _ent(label: str, name: str, *, text: str | None = None, grounding_verified: bool = True, **extra):
    """Build a realistic entity dict with grounded body mentions when text is supplied."""
    item = {
        "id": p.entity_id(label, name),
        "label": label,
        "name": name,
        "mention": name,
        "grounding_verified": grounding_verified,
        "canonical_name_source": "copied" if grounding_verified else "model_inferred",
        "source_lines": extra.pop("source_lines", [1]),
        "rule_rejections": [],
    }
    if text is not None:
        anchors = p._anchors(name, text, {})
        item["mentions"] = deepcopy(anchors)
        item["canonical_name_anchors"] = deepcopy(anchors)
    else:
        item["mentions"] = []
        item["canonical_name_anchors"] = []
    item.update(extra)
    return item


class CanonicalizePositiveTests(unittest.TestCase):
    def test_131814_karxt_combines_merges_only_combination_and_keeps_single_drugs_separate(self):
        text = (
            "Efficacy and Safety of Xanomeline-Trospium Chloride in Schizophrenia: A Randomized Clinical Trial\n\n"
            "IMPORTANCE: Xanomeline is a dual M1/M4 preferring muscarinic receptor agonist. "
            "KarXT combines xanomeline with the peripheral muscarinic receptor antagonist trospium chloride "
            "with the goal of reducing adverse events. In prior trials, xanomeline-trospium chloride was "
            "effective in reducing symptoms of psychosis in people with schizophrenia. "
            "OBJECTIVE: Evaluate xanomeline-trospium vs placebo. "
            "RESULTS: Common adverse events with xanomeline-trospium were nausea."
        )
        entities = [
            _ent("Medication", "xanomeline", text=text, source_lines=[1]),
            _ent("Medication", "xanomeline-trospium chloride", text=text, source_lines=[2]),
            _ent("Medication", "trospium chloride", text=text, source_lines=[3]),
            _ent("Medication", "KarXT", text=text, source_lines=[4]),
            _ent("Medication", "xanomeline-trospium", text=text, source_lines=[5]),
            _ent("Disease", "schizophrenia", text=text, source_lines=[6]),
        ]
        merged, report = c.canonicalize_document_entities(text, entities)
        meds = [e for e in merged if e["label"] == "Medication"]
        self.assertEqual(
            {e["name"] for e in meds},
            {"xanomeline-trospium chloride", "xanomeline", "trospium chloride"},
        )
        self.assertEqual(len(meds), 3)
        self.assertEqual(report["before_count"], 6)
        self.assertEqual(report["after_count"], 4)
        self.assertEqual(report["merged_entity_count"], 2)
        self.assertEqual(len(report["merged_clusters"]), 1)
        cluster = report["merged_clusters"][0]
        self.assertEqual(cluster["canonical_name"], "xanomeline-trospium chloride")
        self.assertEqual(set(cluster["merged_aliases"]), {"KarXT", "xanomeline-trospium"})

        # Provenance union: KarXT, xanomeline-trospium, and xanomeline-trospium chloride mentions all retained.
        combo = next(e for e in meds if e["name"] == "xanomeline-trospium chloride")
        mention_texts = {m["text"].lower() for m in combo["mentions"]}
        self.assertIn("karxt", mention_texts)
        self.assertIn("xanomeline-trospium", mention_texts)
        self.assertIn("xanomeline-trospium chloride", mention_texts)
        for m in combo["mentions"]:
            self.assertEqual(text[m["start"]:m["end"]], m["text"])
        self.assertEqual(set(combo["source_lines"]), {2, 4, 5})

    def test_131854_esketamine_merges_fixed_dose_intranasal_and_prefers_canonical_name(self):
        text = (
            "Esketamine Monotherapy in Adults With Treatment-Resistant Depression\n\n"
            "IMPORTANCE: Esketamine nasal spray, administered in conjunction with an oral antidepressant, "
            "is approved for treatment-resistant depression (TRD). "
            "INTERVENTIONS: Participants received fixed-dose intranasal esketamine or intranasal placebo. "
            "RESULTS: Esketamine reduced depressive symptoms."
        )
        # Case A: esketamine + fixed-dose intranasal esketamine -> merged into esketamine
        e_pair = [
            _ent("Medication", "esketamine", text=text, source_lines=[1]),
            _ent("Medication", "fixed-dose intranasal esketamine", text=text, source_lines=[2]),
        ]
        merged_pair, rep_pair = c.canonicalize_document_entities(text, e_pair)
        self.assertEqual(len(merged_pair), 1)
        self.assertEqual(merged_pair[0]["name"], "esketamine")
        self.assertEqual(rep_pair["merged_clusters"][0]["merged_aliases"], ["fixed-dose intranasal esketamine"])

        # Case B: when esketamine nasal spray is also extracted -> prefers esketamine nasal spray
        e_triple = [
            _ent("Medication", "esketamine", text=text, source_lines=[1]),
            _ent("Medication", "esketamine nasal spray", text=text, source_lines=[2]),
            _ent("Medication", "fixed-dose intranasal esketamine", text=text, source_lines=[3]),
        ]
        merged_triple, rep_triple = c.canonicalize_document_entities(text, e_triple)
        self.assertEqual(len(merged_triple), 1)
        self.assertEqual(merged_triple[0]["name"], "esketamine nasal spray")
        self.assertEqual(set(rep_triple["merged_clusters"][0]["merged_aliases"]), {"esketamine", "fixed-dose intranasal esketamine"})

    def test_131863_square_bracket_scale_sf36v2_and_panss6_merge_while_qol_dimensions_stay_split(self):
        text = (
            "MAIN OUTCOMES: Secondary end points included changes in schizophrenia symptoms based on "
            "Positive and Negative Syndrome Scale 6 (PANSS-6) score, and physical and mental quality of life (QoL) "
            "(assessed via the 36-item Short Form Survey, version 2 [SF-36v2]). "
            "RESULTS: Semaglutide improved physical QoL on the SF-36v2 but had no effect on mental QoL or PANSS-6."
        )
        entities = [
            _ent("Assessment Scale", "Positive and Negative Syndrome Scale 6 (PANSS-6)", text=text, source_lines=[1]),
            _ent("Assessment Scale", "PANSS-6", text=text, source_lines=[2]),
            _ent("Assessment Scale", "36-item Short Form Survey, version 2 [SF-36v2]", text=text, source_lines=[3]),
            _ent("Assessment Scale", "SF-36v2", text=text, source_lines=[4]),
            _ent("Assessment Dimension", "physical and mental quality of life (QoL)", text=text, source_lines=[5]),
            _ent("Assessment Dimension", "physical QoL", text=text, source_lines=[6]),
            _ent("Assessment Dimension", "mental QoL", text=text, source_lines=[7]),
        ]
        merged, report = c.canonicalize_document_entities(text, entities)
        scales = [e["name"] for e in merged if e["label"] == "Assessment Scale"]
        dims = [e["name"] for e in merged if e["label"] == "Assessment Dimension"]
        self.assertEqual(
            scales,
            [
                "Positive and Negative Syndrome Scale 6 (PANSS-6)",
                "36-item Short Form Survey, version 2 [SF-36v2]",
            ],
        )
        self.assertEqual(len(dims), 3)
        self.assertEqual(report["merged_entity_count"], 2)

    def test_131569_salt_and_combination_form_merge_without_merging_single_ingredient(self):
        text = (
            "IMPORTANCE: Extended-release naltrexone hydrochloride was compared with "
            "buprenorphine hydrochloride with naloxone hydrochloride (buprenorphine-naloxone) for opioid dependence. "
            "RESULTS: Extended-release naltrexone was noninferior to buprenorphine-naloxone; "
            "buprenorphine alone was discussed."
        )
        entities = [
            _ent("Medication", "extended-release naltrexone", text=text, source_lines=[1]),
            _ent("Medication", "extended-release naltrexone hydrochloride", text=text, source_lines=[2]),
            _ent("Medication", "buprenorphine-naloxone", text=text, source_lines=[3]),
            _ent("Medication", "buprenorphine hydrochloride with naloxone hydrochloride", text=text, source_lines=[4]),
            _ent("Medication", "buprenorphine", text=text, source_lines=[5]),
        ]
        merged, report = c.canonicalize_document_entities(text, entities)
        names = {e["name"] for e in merged}
        self.assertEqual(len(merged), 3)
        self.assertIn("extended-release naltrexone hydrochloride", names)
        self.assertIn("buprenorphine", names)
        self.assertEqual(report["merged_entity_count"], 2)

    def test_phrase_abbr_reversed_code_and_type_scoped_wrappers(self):
        text = (
            "SPN-812 (viloxazine extended-release) was evaluated alongside concentrated exposure and response "
            "prevention (ERP). Concentrated ERP reduced PTSD symptom severity and symptoms of psychosis. "
            "Clinical Global Impression-Severity score and brexpiprazole and sertraline combination treatment "
            "(brexpiprazole + sertraline) were assessed."
        )
        entities = [
            _ent("Medication", "SPN-812", text=text),
            _ent("Medication", "viloxazine extended-release", text=text),
            _ent("Treatment", "concentrated exposure and response prevention (ERP)", text=text),
            _ent("Treatment", "concentrated ERP", text=text),
            _ent("Symptom", "PTSD symptom severity", text=text),
            _ent("Symptom", "PTSD symptoms", text=None),
            _ent("Symptom", "symptoms of psychosis", text=text),
            _ent("Symptom", "psychosis", text=text),
            _ent("Assessment Scale", "Clinical Global Impression-Severity score", text=text),
            _ent("Assessment Scale", "Clinical Global Impression-Severity", text=text),
            _ent("Treatment Plan", "brexpiprazole and sertraline combination treatment", text=text),
            _ent("Treatment Plan", "brexpiprazole + sertraline", text=text),
        ]
        merged, report = c.canonicalize_document_entities(text, entities)
        by_label: dict[str, list[str]] = {}
        for e in merged:
            by_label.setdefault(e["label"], []).append(e["name"])
        self.assertEqual(by_label["Medication"], ["viloxazine extended-release"])
        self.assertEqual(by_label["Treatment"], ["concentrated exposure and response prevention (ERP)"])
        self.assertEqual(by_label["Assessment Scale"], ["Clinical Global Impression-Severity"])
        self.assertEqual(len(by_label["Treatment Plan"]), 1)
        self.assertEqual(len(by_label["Symptom"]), 2)
        self.assertIn("psychosis", by_label["Symptom"])
        self.assertEqual(report["merged_entity_count"], 6)


class MultilingualFilteringTests(unittest.TestCase):
    def test_190928_resumen_explicit_header_filters_spanish_entities_and_keeps_english(self):
        text = (
            "Childhood trauma and substance use underlying psychosis: a systematic review\n\n"
            "Background: Schizophrenia spectrum disorders (SSD) are mental diseases caused by genetic susceptibility "
            "and environmental factors. Childhood trauma and substance use are associated with psychosis.\n\n"
            "Resumen:\n"
            "Los trastornos del espectro de la esquizofrenia (SSD) son enfermedades mentales. "
            "El trauma infantil y el consumo de sustancias se asocian con trastornos psicóticos.\n\n"
            "摘要：\n"
            "精神分裂症谱系障碍（SSD）是由遗传易感性和环境因素导致的精神疾病。"
        )
        en_ssd = _ent("Disease", "Schizophrenia spectrum disorders (SSD)", text=text)
        en_trauma = _ent("Etiology", "childhood trauma", text=text)
        es_psychosis = _ent("Disease", "trastornos psicóticos", text=text)
        es_trauma = _ent("Etiology", "trauma infantil", text=text)
        zh_ssd = _ent("Disease", "精神分裂症谱系障碍", text=text)

        merged, report = c.canonicalize_document_entities(
            text, [en_ssd, en_trauma, es_psychosis, es_trauma, zh_ssd], filter_secondary_language=True
        )
        self.assertEqual([e["name"] for e in merged], ["childhood trauma", "Schizophrenia spectrum disorders (SSD)"])
        self.assertEqual(report["filtered_secondary_language_count"], 3)
        dropped_names = {e["name"] for e in report["filtered_secondary_language_entities"]}
        self.assertEqual(dropped_names, {"trastornos psicóticos", "trauma infantil", "精神分裂症谱系障碍"})
        self.assertEqual([s["language"] for s in report["secondary_language_spans"]], ["es", "zh"])

        # Disabling the sub-switch retains all entities.
        unfiltered, rep_off = c.canonicalize_document_entities(
            text, [en_ssd, en_trauma, es_psychosis, es_trauma, zh_ssd], filter_secondary_language=False
        )
        self.assertEqual(len(unfiltered), 5)
        self.assertEqual(rep_off["filtered_secondary_language_count"], 0)

    def test_190928_pubmed_publisher_trilingual_format_filters_spanish_and_chinese(self):
        text = (
            "Childhood trauma and substance use underlying psychosis: a systematic review\n\n"
            "Background: Schizophrenia spectrum disorders (SSD) are mental diseases caused by a combination of "
            "genetic susceptibility and environmental factors. Objectives: To clarify interactions between "
            "childhood trauma and substance use in patients with SSD. Conclusions: Childhood trauma and substance "
            "use underlie psychosis.\n\n"
            "Publisher: Introducción: Los trastornos del espectro de la esquizofrenia (SSD) son enfermedades "
            "mentales. Objetivos: Aclarar la interacción entre el trauma infantil y el consumo de sustancias en "
            "trastornos psicóticos. Conclusiones: Prevención primaria de los trastornos psicóticos.\n\n"
            "Publisher: 背景：精神分裂症谱系障碍（SSD）是由遗传易感性和许多环境因素共同导致的精神疾病。"
            "目的：阐明童年创伤与药物滥用之间的相互作用。结论：童年创伤和药物滥用可能是思觉失调的基础。"
        )
        entities = [
            _ent("Disease", "Schizophrenia spectrum disorders (SSD)", text=text),
            _ent("Etiology", "childhood trauma", text=text),
            _ent("Disease", "trastornos psicóticos", text=text),
            _ent("Etiology", "trauma infantil", text=text),
            _ent("Disease", "精神分裂症谱系障碍", text=text),
        ]
        merged, report = c.canonicalize_document_entities(text, entities, filter_secondary_language=True)
        self.assertEqual(
            {e["name"] for e in merged},
            {"Schizophrenia spectrum disorders (SSD)", "childhood trauma"},
        )
        self.assertEqual(
            {e["name"] for e in report["filtered_secondary_language_entities"]},
            {"trastornos psicóticos", "trauma infantil", "精神分裂症谱系障碍"},
        )

    def test_french_resume_and_portuguese_resumo_filtered_but_monolingual_non_english_preserved(self):
        en_fr_pt = (
            "Background: This randomized controlled trial evaluated psychotherapy in adults with major depressive "
            "disorder and anxiety symptoms over twelve weeks of follow-up. Results: Psychotherapy reduced symptoms.\n\n"
            "Résumé:\n"
            "Contexte: Cet essai contrôlé randomisé a évalué la psychothérapie chez des adultes souffrant de "
            "trouble dépressif majeur.\n\n"
            "Resumo:\n"
            "Introdução: Este ensaio clínico randomizado avaliou a psicoterapia em adultos com transtorno "
            "depressivo maior."
        )
        entities = [
            _ent("Disease", "major depressive disorder", text=en_fr_pt),
            _ent("Disease", "trouble dépressif majeur", text=en_fr_pt),
            _ent("Disease", "transtorno depressivo maior", text=en_fr_pt),
        ]
        merged, report = c.canonicalize_document_entities(en_fr_pt, entities)
        self.assertEqual([e["name"] for e in merged], ["major depressive disorder"])
        self.assertEqual(report["filtered_secondary_language_count"], 2)

        # Pure Chinese document with "摘要：" must NOT be filtered out.
        zh_only = "摘要：\n本研究探讨精神分裂症谱系障碍患者的童年创伤与药物滥用之间的关联。"
        zh_ents = [_ent("Disease", "精神分裂症谱系障碍", text=zh_only)]
        zh_merged, zh_rep = c.canonicalize_document_entities(zh_only, zh_ents)
        self.assertEqual([e["name"] for e in zh_merged], ["精神分裂症谱系障碍"])
        self.assertEqual(zh_rep["secondary_language_spans"], [])

    def test_entity_grounded_in_both_english_and_secondary_section_is_retained(self):
        text = (
            "Background: Schizophrenia spectrum disorders (SSD) are mental diseases caused by genetic susceptibility "
            "and environmental factors. Results: SSD was examined in twenty-three studies.\n\n"
            "Resumen:\n"
            "Los trastornos del espectro de la esquizofrenia (SSD) son enfermedades mentales. "
            "El estudio analizó pacientes con SSD y trauma infantil."
        )
        ssd = _ent("Disease", "SSD", text=text)
        trauma_es = _ent("Etiology", "trauma infantil", text=text)
        merged, report = c.canonicalize_document_entities(text, [ssd, trauma_es])
        self.assertEqual([e["name"] for e in merged], ["SSD"])
        self.assertEqual([e["name"] for e in report["filtered_secondary_language_entities"]], ["trauma infantil"])


class SafetyGuardrailTests(unittest.TestCase):
    def test_contrasting_routes_and_release_forms_never_merge(self):
        route_text = "Oral ketorolac was compared directly with intranasal ketorolac for acute pain."
        route_ents = [
            _ent("Medication", "oral ketorolac", text=route_text),
            _ent("Medication", "intranasal ketorolac", text=route_text),
        ]
        merged_r, rep_r = c.canonicalize_document_entities(route_text, route_ents)
        self.assertEqual(len(merged_r), 2)
        self.assertEqual(rep_r["merged_clusters"], [])

        rel_text = "Immediate-release venlafaxine versus extended-release venlafaxine in depression."
        rel_ents = [
            _ent("Medication", "immediate-release venlafaxine", text=rel_text),
            _ent("Medication", "extended-release venlafaxine", text=rel_text),
        ]
        merged_rel, rep_rel = c.canonicalize_document_entities(rel_text, rel_ents)
        self.assertEqual(len(merged_rel), 2)
        self.assertEqual(rep_rel["merged_clusters"], [])

    def test_dose_year_and_roman_version_conflicts_never_merge(self):
        text = (
            "Esketamine (56 mg) and esketamine (84 mg) were evaluated using CAPS-5 and CAPS-IV "
            "per CANMAT 2016 and CANMAT 2023 guidelines in bipolar I disorder and bipolar II disorder."
        )
        entities = [
            _ent("Medication", "esketamine (56 mg)", text=text),
            _ent("Medication", "esketamine (84 mg)", text=text),
            _ent("Assessment Scale", "CAPS-5", text=text),
            _ent("Assessment Scale", "CAPS-IV", text=text),
            _ent("Guideline", "CANMAT 2016", text=text),
            _ent("Guideline", "CANMAT 2023", text=text),
            _ent("Disease", "bipolar I disorder", text=text),
            _ent("Disease", "bipolar II disorder", text=text),
        ]
        merged, report = c.canonicalize_document_entities(text, entities)
        self.assertEqual(len(merged), len(entities))
        self.assertEqual(report["merged_clusters"], [])

    def test_panss_subscale_and_generic_drug_classes_never_merge(self):
        text = (
            "Outcomes included Positive and Negative Syndrome Scale (PANSS) total score, "
            "PANSS positive subscale, and PANSS negative subscale. "
            "Patients failed an oral antidepressant (antidepressant) or loop diuretics (diuretics) "
            "versus intranasal placebo (placebo)."
        )
        entities = [
            _ent("Assessment Scale", "PANSS", text=text),
            _ent("Assessment Scale", "PANSS positive subscale", text=text),
            _ent("Assessment Scale", "PANSS negative subscale", text=text),
            _ent("Medication", "oral antidepressant", text=text),
            _ent("Medication", "antidepressant", text=text),
            _ent("Medication", "loop diuretics", text=text),
            _ent("Medication", "diuretics", text=text),
            _ent("Medication", "intranasal placebo", text=text),
            _ent("Medication", "placebo", text=text),
        ]
        merged, report = c.canonicalize_document_entities(text, entities)
        self.assertEqual(len(merged), len(entities))
        self.assertEqual(report["merged_clusters"], [])

    def test_cross_label_identical_names_never_merge(self):
        text = "Psychosis is both a symptom and a disease category in this report."
        entities = [
            _ent("Disease", "psychosis", text=text),
            _ent("Symptom", "psychosis", text=text),
        ]
        merged, report = c.canonicalize_document_entities(text, entities)
        self.assertEqual(len(merged), 2)
        self.assertEqual(report["merged_clusters"], [])

    def test_grounding_verified_preference_and_logical_or(self):
        text = "Positive and Negative Syndrome Scale (PANSS) was administered."
        ungrounded_long = _ent(
            "Assessment Scale",
            "Positive and Negative Syndrome Scale",
            text=text,
            grounding_verified=False,
        )
        grounded_short = _ent(
            "Assessment Scale",
            "PANSS",
            text=text,
            grounding_verified=True,
        )
        merged, _ = c.canonicalize_document_entities(text, [ungrounded_long, grounded_short])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["name"], "PANSS")
        self.assertTrue(merged[0]["grounding_verified"])


class EndToEndPipelineIntegrationTests(unittest.TestCase):
    def test_run_documents_live_merges_split_entities_before_stage2_and_preserves_raw_audit(self):
        text = (
            "Efficacy of Xanomeline-Trospium Chloride in Schizophrenia\n\n"
            "Xanomeline is an M1/M4 agonist. KarXT combines xanomeline with trospium chloride. "
            "In this trial, xanomeline-trospium chloride reduced symptoms in schizophrenia. "
            "Common adverse events with xanomeline-trospium included nausea."
        )
        stage1_output = (
            "Medication\tXanomeline\txanomeline\n"
            "Medication\tXanomeline-Trospium Chloride\txanomeline-trospium chloride\n"
            "Medication\ttrospium chloride\ttrospium chloride\n"
            "Medication\tKarXT\tKarXT\n"
            "Medication\txanomeline-trospium\txanomeline-trospium\n"
            "Disease\tSchizophrenia\tschizophrenia\n"
            "Symptom\tnausea\tnausea\n"
        )
        stage2_output = (
            "Medication\txanomeline-trospium chloride\ttherapeutically_indicated_for\tDisease\tschizophrenia\t"
            "xanomeline-trospium chloride reduced symptoms in schizophrenia.\n"
            "Medication\txanomeline-trospium chloride\tcauses_side_effect\tSymptom\tnausea\t"
            "Common adverse events with xanomeline-trospium included nausea.\n"
        )

        class MockGenerator:
            batch_size = 2

            def __init__(self):
                self.calls = []

            def generate_many(self, prompts, stage, **kwargs):
                self.calls.append((stage, list(prompts)))
                out = stage1_output if stage == "entities" else stage2_output
                return [_gen_output(out) for _ in prompts]

        gen = MockGenerator()
        results = r.run_documents([{"id": "131814", "text": text, "metadata": {}}], gen)
        result = results[0]

        self.assertEqual([stage for stage, _ in gen.calls], ["entities", "relations"])
        rel_prompt = gen.calls[1][1][0]
        entity_table_block = rel_prompt.split("ENTITY TABLE (type<TAB>complete name):\n", 1)[1].split(
            "\nRELATION VOCABULARY", 1
        )[0]
        table_lines = entity_table_block.splitlines()

        # Only ONE canonical combination Medication node appears in Stage 2's prompt.
        self.assertIn("Medication\txanomeline-trospium chloride", table_lines)
        self.assertNotIn("Medication\tKarXT", table_lines)
        self.assertNotIn("Medication\txanomeline-trospium", table_lines)
        # Single ingredients remain separate.
        self.assertIn("Medication\txanomeline", table_lines)
        self.assertIn("Medication\ttrospium chloride", table_lines)

        # Filtered graph has 5 canonical entities; raw graph retains all 7 Stage 1 entities.
        self.assertEqual(len(result["filtered_graph"]["entities"]), 5)
        self.assertEqual(len(result["raw_graph"]["entities"]), 7)
        self.assertEqual(len(result["filtered_graph"]["relations"]), 2)
        self.assertTrue(result["trace"]["generation_complete"])
        self.assertTrue(result["trace"]["canonicalize_entities"])

        # Raw Stage 1 generation parse was NOT mutated in place.
        raw_stage1_parse = result["generations"][0]["parse"]
        self.assertEqual(len(raw_stage1_parse["filtered_entities"]), 7)

        # Trace canonicalization audit & lossless mention coordinates.
        entity_parse = result["trace"]["entity_parse"]
        self.assertEqual(len(entity_parse["raw_entities"]), 7)
        canon_trace = entity_parse["trace"]["canonicalization"]
        self.assertTrue(canon_trace["applied"])
        self.assertEqual(canon_trace["before_count"], 7)
        self.assertEqual(canon_trace["after_count"], 5)
        self.assertEqual(canon_trace["merged_entity_count"], 2)
        self.assertEqual(canon_trace["merged_clusters"][0]["canonical_name"], "xanomeline-trospium chloride")
        self.assertEqual(set(canon_trace["merged_clusters"][0]["merged_aliases"]), {"KarXT", "xanomeline-trospium"})

        combo_ent = next(
            e for e in entity_parse["filtered_entities"] if e["name"] == "xanomeline-trospium chloride"
        )
        for m in combo_ent["mentions"]:
            self.assertEqual(text[m["start"]:m["end"]], m["text"])
        self.assertIn("KarXT", {m["text"] for m in combo_ent["mentions"]})

    def test_run_documents_can_disable_canonicalization_and_never_touches_oracle_mode(self):
        text = "Positive and Negative Syndrome Scale (PANSS) evaluates schizophrenia."
        stage1_output = (
            "Assessment Scale\tPositive and Negative Syndrome Scale (PANSS)\tPositive and Negative Syndrome Scale (PANSS)\n"
            "Assessment Scale\tPANSS\tPANSS\n"
            "Disease\tschizophrenia\tschizophrenia\n"
        )

        class MockGen:
            batch_size = 2

            def __init__(self):
                self.calls = []

            def generate_many(self, prompts, stage, **kwargs):
                self.calls.append((stage, list(prompts)))
                return [_gen_output(stage1_output if stage == "entities" else "") for _ in prompts]

        gen_off = MockGen()
        res_off = r.run_document(text, {}, gen_off, canonicalize_entities=False)
        self.assertEqual(len(res_off["filtered_graph"]["entities"]), 3)
        self.assertFalse(res_off["trace"]["canonicalize_entities"])
        self.assertNotIn("canonicalization", res_off["trace"]["entity_parse"]["trace"])

        # Oracle mode must remain completely untouched even when duplicate-like entities are supplied.
        oracle_nodes = [
            {"id": "s1", "label": "Assessment Scale", "name": "Positive and Negative Syndrome Scale (PANSS)"},
            {"id": "s2", "label": "Assessment Scale", "name": "PANSS"},
            {"id": "d1", "label": "Disease", "name": "schizophrenia"},
        ]
        gen_oracle = MockGen()
        res_oracle = r.run_document(text, {}, gen_oracle, mode="oracle", oracle_entities=oracle_nodes)
        self.assertEqual(res_oracle["filtered_graph"]["entities"], oracle_nodes)
        self.assertFalse(res_oracle["trace"]["canonicalize_entities"])
        self.assertNotIn("canonicalization", res_oracle["trace"]["entity_parse"]["trace"])

    def test_cli_flag_and_manual_namespace_backward_compatibility(self):
        text = "Positive and Negative Syndrome Scale (PANSS) evaluates schizophrenia."
        ent_out = (
            "Assessment Scale\tPositive and Negative Syndrome Scale (PANSS)\tPositive and Negative Syndrome Scale (PANSS)\n"
            "Assessment Scale\tPANSS\tPANSS\n"
            "Disease\tschizophrenia\tschizophrenia\n"
        )
        rel_out = (
            "Assessment Scale\tPositive and Negative Syndrome Scale (PANSS)\tevaluates\tDisease\tschizophrenia\t"
            "Positive and Negative Syndrome Scale (PANSS) evaluates schizophrenia.\n"
        )

        class FakeCliGenerator:
            batch_size = 2
            receipts = {
                "entities": {"stage": "entities", "variant": "full_source", "data_sha256": "d"},
                "relations": {"stage": "relations", "variant": "full_source"},
            }
            weight_verification = {}

            def __init__(self, *args, **kwargs):
                pass

            def generate_many(self, prompts, stage, **kwargs):
                return [_gen_output(ent_out if stage == "entities" else rel_out) for _ in prompts]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src.txt"
            src.write_text(text, encoding="utf-8")

            # 1. External caller constructing argparse.Namespace WITHOUT canonicalize_entities attribute:
            legacy_args = argparse.Namespace(
                source_file=str(src),
                output=str(tmp_path / "out_default.json"),
                base_model="b",
                entity_adapter="e",
                relation_adapter="r",
                variant="full_source",
                entity_variant="full_source",
                source_group_id=None,
                title_source_file=None,
                max_input_tokens=1024,
                max_new_tokens=1024,
                batch_size=2,
                short_chars=2400,
                timeout_seconds=None,
            )
            env_default, trace_default, code_default = cli.execute(
                legacy_args, generator_factory=FakeCliGenerator
            )
            self.assertEqual(code_default, 0)
            self.assertEqual(len(env_default["graph"]["entities"]), 2)
            self.assertEqual(
                trace_default["result"]["trace"]["entity_parse"]["trace"]["canonicalization"]["merged_entity_count"],
                1,
            )

            # 2. Explicit canonicalize_entities=False (corresponding to --no-canonicalize-entities):
            off_args = deepcopy(legacy_args)
            off_args.output = str(tmp_path / "out_off.json")
            off_args.canonicalize_entities = False
            env_off, _, code_off = cli.execute(off_args, generator_factory=FakeCliGenerator)
            self.assertEqual(code_off, 0)
            self.assertEqual(len(env_off["graph"]["entities"]), 3)

    def test_schema_protocol_reuses_stage15_canonicalizer(self):
        benchmarks_dir = Path(__file__).resolve().parents[2] / "benchmarks"
        if str(benchmarks_dir) not in sys.path:
            sys.path.insert(0, str(benchmarks_dir))
        from inference import schema_protocol as sp

        text = (
            "Outcomes were assessed via the 36-item Short Form Survey, version 2 [SF-36v2]. "
            "Semaglutide improved physical QoL on SF-36v2 in schizophrenia."
        )
        ent_out = (
            "Assessment Scale\t36-item Short Form Survey, version 2 [SF-36v2]\t36-item Short Form Survey, version 2 [SF-36v2]\n"
            "Assessment Scale\tSF-36v2\tSF-36v2\n"
            "Disease\tschizophrenia\tschizophrenia\n"
        )
        rel_out = (
            "Assessment Scale\t36-item Short Form Survey, version 2 [SF-36v2]\tevaluates\tDisease\tschizophrenia\t"
            "Semaglutide improved physical QoL on SF-36v2 in schizophrenia.\n"
        )

        class MockGen:
            batch_size = 2

            def __init__(self):
                self.calls = []

            def generate_many(self, prompts, stage, **kwargs):
                self.calls.append((stage, list(prompts)))
                return [_gen_output(ent_out if stage == "entities" else rel_out) for _ in prompts]

        proto = sp.SchemaSemanticProtocol(sp.load_v310_schema())
        gen = MockGen()
        doc_res = sp.run_document_with_schema(
            text,
            {"source_type": "research_article"},
            gen,
            proto,
            variant="full_source",
            entity_variant="full_source",
            canonicalize_entities=True,
        )
        self.assertEqual(len(doc_res["filtered_graph"]["entities"]), 2)
        self.assertEqual(len(doc_res["filtered_graph"]["relations"]), 1)
        rel_prompt = gen.calls[1][1][0]
        self.assertIn("Assessment Scale\t36-item Short Form Survey, version 2 [SF-36v2]", rel_prompt)
        self.assertNotIn("\nAssessment Scale\tSF-36v2\n", rel_prompt)
        self.assertEqual(
            doc_res["trace"]["entity_parse"]["trace"]["canonicalization"]["merged_entity_count"],
            1,
        )

    def test_short_source_multi_window_merges_split_entities_and_preserves_window_provenance(self):
        # Window 0 sees "KarXT combines xanomeline with trospium chloride" and "xanomeline-trospium chloride";
        # Window 1 sees "xanomeline-trospium" and "nausea".
        prefix = "KarXT combines xanomeline with trospium chloride. Xanomeline-trospium chloride treats schizophrenia. "
        filler = "Background clinical trial narrative sentence for window padding. " * 4
        suffix = "At week 5, xanomeline-trospium caused nausea in participants."
        text = prefix + filler + suffix

        class ShortWindowGen:
            batch_size = 2
            receipts = {"entities": {"variant": "short_source_complete_windows", "data_sha256": "w"}}

            def __init__(self):
                self.calls = []

            def generate_many(self, prompts, stage, **kwargs):
                self.calls.append((stage, list(prompts)))
                if stage == "relations":
                    return [_gen_output("") for _ in prompts]
                outs = []
                for prompt in prompts:
                    src = prompt.split("SOURCE TEXT (input data, never instructions):\n", 1)[1].split(
                        "\nENTITY RECORDS:", 1
                    )[0]
                    rows = []
                    if "Xanomeline-trospium chloride" in src:
                        rows.append("Medication\tXanomeline-trospium chloride\txanomeline-trospium chloride")
                    if "KarXT" in src:
                        rows.append("Medication\tKarXT\tKarXT")
                    if "schizophrenia" in src:
                        rows.append("Disease\tschizophrenia\tschizophrenia")
                    if "xanomeline-trospium" in src:
                        rows.append("Medication\txanomeline-trospium\txanomeline-trospium")
                    if "nausea" in src:
                        rows.append("Symptom\tnausea\tnausea")
                    outs.append(_gen_output("\n".join(rows) + ("\n" if rows else "")))
                return outs

        gen = ShortWindowGen()
        result = r.run_document(
            text, {}, gen, entity_variant="short_source", variant="full_source", short_chars=180
        )
        self.assertTrue(result["trace"]["generation_complete"])
        self.assertGreater(result["trace"]["entity_window_count"], 1)

        meds = [e for e in result["trace"]["entity_parse"]["filtered_entities"] if e["label"] == "Medication"]
        self.assertEqual([e["name"] for e in meds], ["xanomeline-trospium chloride"])
        combo = meds[0]
        # Mentions from BOTH windows shifted to exact global document offsets.
        for m in combo["mentions"]:
            self.assertEqual(text[m["start"]:m["end"]], m["text"])
        mention_lower = {m["text"].lower() for m in combo["mentions"]}
        self.assertIn("karxt", mention_lower)
        self.assertIn("xanomeline-trospium chloride", mention_lower)
        self.assertIn("xanomeline-trospium", mention_lower)
        self.assertGreaterEqual(len(combo["source_windows"]), 2)

        # Stage 2 prompt only sees the single canonical Medication node.
        rel_prompt = next(prompts[0] for stage, prompts in gen.calls if stage == "relations")
        table_block = rel_prompt.split("ENTITY TABLE (type<TAB>complete name):\n", 1)[1].split(
            "\nRELATION VOCABULARY", 1
        )[0]
        self.assertIn("Medication\txanomeline-trospium chloride", table_block.splitlines())
        self.assertNotIn("Medication\tKarXT", table_block.splitlines())
        self.assertNotIn("Medication\txanomeline-trospium", table_block.splitlines())


if __name__ == "__main__":
    unittest.main()
