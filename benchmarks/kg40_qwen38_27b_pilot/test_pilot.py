#!/usr/bin/env python3
"""Weight-free unit tests for the self-contained Qwen3.8-27B KG40 pilot suite."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

PILOT_DIR = Path(__file__).resolve().parent
ROOT = PILOT_DIR.parents[1]
QWEN38_SCRIPTS = ROOT / "experiments" / "qwen38_27b_schema1115_two_stage" / "scripts"
for _path in (PILOT_DIR, ROOT / "agent", ROOT / "benchmarks", QWEN38_SCRIPTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import evaluate_pilot
import pilot_protocol
import qwen38_npu_generator as gen_mod
import run_pilot
import train_qwen38_npu


class FakeParam:
    def __init__(self, shape, data_bytes):
        self.shape = shape
        self._bytes = data_bytes

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def contiguous(self):
        return self

    def numpy(self):
        return self

    def tobytes(self):
        return self._bytes


class FakePeftModel:
    def __init__(self):
        self.active_adapter = None
        self.disabled_count = 0
        self.adapter_disabled = False
        self.calls = []
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(max_position_embeddings=131072)
        )

    def set_adapter(self, name):
        self.active_adapter = name
        self.calls.append(("set_adapter", name))

    @contextmanager
    def disable_adapter(self):
        self.adapter_disabled = True
        self.disabled_count += 1
        self.calls.append(("disable_adapter_enter", None))
        try:
            yield
        finally:
            self.adapter_disabled = False
            self.calls.append(("disable_adapter_exit", None))


class MockGenerator:
    def __init__(self, entity_fn, relation_fn=None, *, batch_size=2, stage2_mode="base"):
        self.entity_fn = entity_fn
        self.relation_fn = relation_fn
        self.batch_size = batch_size
        self.stage2_mode = stage2_mode
        self.calls = []
        self.receipts = {"entities": {"variant": "short_source_complete_windows", "data_sha256": "a" * 64}}
        self.weight_verification = {
            "entities": {"expected_sha256": "b" * 64, "loaded_sha256": "b" * 64, "load_attempts": 1},
            "relations": {"mode": stage2_mode, "adapter_loaded": False},
        }
        self.device_info = {"device": "npu", "device_count": 2, "stage2_mode": stage2_mode}
        self.sdpa_verification = {
            "recommended_attn_implementation": "sdpa",
            "patched": False,
            "bool_mask_mode": "native",
            "gqa_mode": "native",
        }
        self.delta_rule_verification = {"patched": True, "bound_layer_instances": 48}

    def generate_many(self, prompts, stage, *, deadline=None):
        self.calls.append((stage, len(prompts)))
        results = []
        for prompt in prompts:
            if stage == "entities":
                out = self.entity_fn(prompt)
            else:
                if self.relation_fn is None:
                    raise AssertionError("Relation stage should not have been called")
                out = self.relation_fn(prompt)
            if isinstance(out, str):
                results.append({
                    "completion_text": out,
                    "trace": {
                        "complete": True,
                        "eos_observed": True,
                        "budget_exhausted": False,
                        "deadline_exhausted": False,
                        "error": None,
                    },
                })
            else:
                results.append(out)
        return results


class PilotProtocolTests(unittest.TestCase):
    def setUp(self):
        self.schema = pilot_protocol.load_pilot_schema("v3.1.0")
        self.proto = pilot_protocol.PilotSemanticProtocol(self.schema)

    def test_v310_schema_counts_and_prompt_prefix(self):
        self.assertEqual(self.schema.name, "v3.1.0")
        self.assertEqual(len(self.schema.entity_labels), 16)
        self.assertNotIn("Prognosis", self.schema.entity_labels)
        self.assertNotIn("Predisposing Factor", self.schema.entity_labels)
        self.assertEqual(len(self.schema.target_type_rules), 60)
        self.assertEqual(sum(len(v) for v in self.schema.target_type_rules.values()), 103)

        prompt = self.proto.build_entity_prompt("Lithium treats bipolar disorder.", {"source_type": "free_text"})
        self.assertIn("Schema: medical-kg-extraction-v3.1.0; authority source SHA256:", prompt)
        self.assertIn("For research_article input, clinical entity names must come from the Abstract", prompt)
        self.assertIn("Use these literal types: Disease; Symptom;", prompt)
        self.assertNotIn("Prognosis", prompt)

    def test_cross_schema_entity_drop_keeps_valid_v310_entities(self):
        text = "Lithium achieved remission in bipolar disorder patients."
        completion = (
            "Medication\tLithium\tLithium\n"
            "Prognosis\tremission\tremission\n"
            "Disease\tbipolar disorder\tbipolar disorder\n"
        )
        parsed = self.proto.parse_entities(text, completion, {"source_type": "free_text"}, drop_invalid_records=True)
        self.assertTrue(parsed["valid"])
        self.assertEqual(parsed["dropped_record_count"], 1)
        self.assertEqual(
            {(e["label"], e["name"]) for e in parsed["filtered_entities"]},
            {("Medication", "Lithium"), ("Disease", "bipolar disorder")},
        )
        self.assertEqual(parsed["errors"][0]["reason"], "unknown_entity_type")
        self.assertEqual(parsed["errors"][0]["value"], "Prognosis")

    def test_base_relation_sanitization_and_fault_tolerance(self):
        text = "Esketamine nasal spray treats treatment-resistant depression (TRD) and may cause nausea."
        ent_parsed = self.proto.parse_entities(
            text,
            "Medication\tEsketamine nasal spray\tEsketamine nasal spray\n"
            "Disease\ttreatment-resistant depression (TRD)\ttreatment-resistant depression (TRD)\n"
            "Symptom\tnausea\tnausea\n",
            drop_invalid_records=True,
        )
        entities = ent_parsed["filtered_entities"]
        raw_base_output = (
            "```tsv\n"
            "RELATION RECORDS:\n"
            "source_type\tsource_name\trelation_label\ttarget_type\ttarget_name\tevidence_text\n"
            "\n"
            "Medication\tEsketamine nasal spray\ttherapeutically_indicated_for\tDisease\ttreatment-resistant depression (TRD)\t"
            "Esketamine nasal spray treats treatment-resistant depression (TRD)\n"
            "Medication\tEsketamine nasal spray\tbad_rel\tSymptom\tnausea\tmay cause nausea\n"
            "Here is a trailing explanation line.\n"
            "```\n"
        )
        rel_parsed = self.proto.parse_relations(
            text,
            entities,
            raw_base_output,
            drop_invalid_records=True,
            sanitize_base_output=True,
        )
        self.assertTrue(rel_parsed["valid"])
        self.assertEqual(len(rel_parsed["filtered_relations"]), 1)
        self.assertEqual(rel_parsed["filtered_relations"][0]["relation"], "therapeutically_indicated_for")
        self.assertEqual(rel_parsed["dropped_record_count"], 2)
        san = rel_parsed["base_output_sanitization"]
        self.assertTrue(san["changed"])
        self.assertEqual(san["fences_stripped"], 2)
        self.assertEqual(san["header_lines_removed"], 1)
        self.assertEqual(san["prefix_lines_removed"], 1)

    def test_stage2_failure_preserves_stage1_entities(self):
        text = "Cariprazine treats bipolar I disorder in clinical trials."
        gen = MockGenerator(
            entity_fn=lambda _p: "Medication\tCariprazine\tCariprazine\nDisease\tbipolar I disorder\tbipolar I disorder\n",
            relation_fn=lambda _p: {
                "completion_text": "partial garbage without eos",
                "trace": {
                    "complete": False,
                    "eos_observed": False,
                    "budget_exhausted": True,
                    "deadline_exhausted": False,
                    "error": "missing_eos",
                },
            },
        )
        doc = pilot_protocol.run_pilot_document(
            text, {"source_type": "free_text"}, gen, self.proto, stage2_mode="base"
        )
        self.assertTrue(doc["trace"]["entity_complete"])
        self.assertFalse(doc["trace"]["relation_complete"])
        self.assertEqual(doc["trace"]["relation_status"], "failed")
        self.assertTrue(doc["trace"]["document_status_complete"])
        self.assertEqual(len(doc["filtered_graph"]["entities"]), 2)
        self.assertEqual(len(doc["filtered_graph"]["relations"]), 0)

        doc_strict = pilot_protocol.run_pilot_document(
            text,
            {"source_type": "free_text"},
            gen,
            self.proto,
            stage2_mode="base",
            strict_stage2_status=True,
        )
        self.assertFalse(doc_strict["trace"]["document_status_complete"])

    def test_skip_relations_mode_never_calls_stage2(self):
        text = "Lithium treats bipolar disorder."
        gen = MockGenerator(
            entity_fn=lambda _p: "Medication\tLithium\tLithium\nDisease\tbipolar disorder\tbipolar disorder\n",
            relation_fn=None,
            stage2_mode="skip",
        )
        doc = pilot_protocol.run_pilot_document(
            text, {"source_type": "free_text"}, gen, self.proto, stage2_mode="skip"
        )
        self.assertEqual(gen.calls, [("entities", 1)])
        self.assertTrue(doc["trace"]["entity_complete"])
        self.assertTrue(doc["trace"]["relation_complete"])
        self.assertEqual(doc["trace"]["relation_status"], "skipped")
        self.assertEqual(len(doc["filtered_graph"]["entities"]), 2)
        self.assertEqual(doc["filtered_graph"]["relations"], [])


class GeneratorHelperTests(unittest.TestCase):
    def test_fingerprint_matches_train_qwen38_npu(self):
        sd = {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": FakeParam((4, 8), b"\x00\x01" * 16),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": FakeParam((8, 4), b"\x02\x03" * 16),
        }
        train_fp = train_qwen38_npu.state_dict_adapter_fingerprint(sd)

        class FakeModel:
            def named_parameters(self):
                return [
                    ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.entities.weight", FakeParam((4, 8), b"\x00\x01" * 16)),
                    ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.entities.weight", FakeParam((8, 4), b"\x02\x03" * 16)),
                ]

        infer_fp = gen_mod.model_adapter_fingerprint(FakeModel(), "entities")
        self.assertEqual(infer_fp, train_fp)

    def test_stage_adapter_context_base_disables_and_restores(self):
        stub = object.__new__(gen_mod.Qwen38PilotGenerator)
        stub.model = FakePeftModel()
        stub.stage2_mode = "base"

        with stub._stage_adapter_context("entities"):
            self.assertEqual(stub.model.active_adapter, "entities")
            self.assertFalse(stub.model.adapter_disabled)

        with stub._stage_adapter_context("relations"):
            self.assertTrue(stub.model.adapter_disabled)
        self.assertFalse(stub.model.adapter_disabled)
        self.assertEqual(stub.model.disabled_count, 1)

        with self.assertRaises(RuntimeError):
            with stub._stage_adapter_context("relations"):
                self.assertTrue(stub.model.adapter_disabled)
                raise RuntimeError("boom")
        self.assertFalse(stub.model.adapter_disabled)

    def test_balanced_max_memory_and_nested_context_max(self):
        mem = gen_mod._build_balanced_max_memory(
            "npu",
            {
                "device_count": 2,
                "devices": [
                    {"index": 0, "free_memory_gb": 61.5, "total_memory_gb": 64.0},
                    {"index": 1, "free_memory_gb": 62.0, "total_memory_gb": 64.0},
                ],
            },
        )
        self.assertEqual(mem[0], "51GiB")
        self.assertEqual(mem[1], "52GiB")
        self.assertEqual(mem["cpu"], "120GiB")
        self.assertEqual(gen_mod._resolve_context_max(FakePeftModel()), 131072)


class EndToEndRunnerAndEvalTests(unittest.TestCase):
    def test_run_benchmark_resume_and_evaluate(self):
        kg40 = json.loads((ROOT / "benchmarks/datasets/kg_40/dhy_pilot.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_json = tmp_dir / "preds.json"
            run_dir = tmp_dir / "preds_run"
            eval_dir = tmp_dir / "eval"
            eval_md = tmp_dir / "eval.md"

            def entity_fn(prompt: str) -> str:
                if "Esketamine" in prompt:
                    return (
                        "Medication\tesketamine nasal spray\tesketamine nasal spray\n"
                        "Disease\ttreatment-resistant depression (TRD)\ttreatment-resistant depression (TRD)\n"
                    )
                return "Disease\tbipolar disorder\tbipolar disorder\nMedication\tlithium\tlithium\n"

            def relation_fn(prompt: str) -> str:
                if "esketamine nasal spray" in prompt:
                    return (
                        "```tsv\n"
                        "Medication\tesketamine nasal spray\ttherapeutically_indicated_for\tDisease\ttreatment-resistant depression (TRD)\t"
                        "Esketamine nasal spray, administered in conjunction with an oral antidepressant, is approved for treatment-resistant depression (TRD).\n"
                        "```\n"
                    )
                return "NONE\n"

            gen = MockGenerator(entity_fn, relation_fn, stage2_mode="base")
            args = run_pilot.build_arg_parser().parse_args([
                "--input", str(ROOT / "benchmarks/datasets/kg_40/dhy_pilot.json"),
                "--output", str(out_json),
                "--run-dir", str(run_dir),
                "--limit", "2",
                "--stage2-mode", "base",
                "--schema", "v3.1.0",
            ])
            payload = run_pilot.run_benchmark(kg40, args, generator_factory=lambda _a: gen)
            self.assertEqual(payload["summary"]["complete_documents"], 2)
            self.assertEqual(payload["summary"]["entity_complete_documents"], 2)
            self.assertIn("ner", payload["tasks"])
            self.assertGreater(payload["summary"]["total_entities"], 0)
            self.assertGreater(payload["summary"]["total_relations"], 0)
            self.assertTrue(out_json.is_file())

            # Resume should reuse both cached documents without calling generator again
            args_resume = run_pilot.build_arg_parser().parse_args([
                "--input", str(ROOT / "benchmarks/datasets/kg_40/dhy_pilot.json"),
                "--output", str(out_json),
                "--run-dir", str(run_dir),
                "--limit", "2",
                "--stage2-mode", "base",
                "--schema", "v3.1.0",
                "--resume",
            ])
            def fail_factory(_a):
                raise AssertionError("Generator should not load when all docs are cached")
            resumed = run_pilot.run_benchmark(kg40, args_resume, generator_factory=fail_factory)
            self.assertEqual(resumed["summary"]["complete_documents"], 2)

            # Evaluate against KG40 references
            summary = evaluate_pilot.evaluate_all(out_json, eval_dir, eval_md)
            self.assertTrue(eval_md.is_file())
            self.assertGreaterEqual(len(summary["rows"]), 5)
            md_text = eval_md.read_text(encoding="utf-8")
            self.assertIn("Qwen3.8-27B", md_text)
            self.assertIn("原生底座", md_text)


class ShellScriptTests(unittest.TestCase):
    def test_bash_syntax_and_dry_run(self):
        for name in ("run_kg40_pilot_npu.sh", "submit_kg40_pilot_npu.sh"):
            script = PILOT_DIR / name
            proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=f"bash -n failed for {name}: {proc.stderr}")

        submit = PILOT_DIR / "submit_kg40_pilot_npu.sh"
        dry = subprocess.run(["bash", str(submit), "--dry-run"], capture_output=True, text=True)
        self.assertEqual(dry.returncode, 0, msg=dry.stderr)
        out = dry.stdout
        self.assertIn("NPU=2, CPU=40, MEM=240G", out)
        self.assertIn(":v3.0", out)
        self.assertIn("STAGE2_MODE      : base", out)
        self.assertIn("SCHEMA / WINDOW  : v3.1.0 / 3200:600", out)
        self.assertIn("benchmarks/kg40_qwen38_27b_pilot/predictions/", out)
        self.assertIn("benchmarks/kg40_qwen38_27b_pilot/result/", out)
        self.assertIn("benchmarks/kg40_qwen38_27b_pilot/logs/", out)
        self.assertIn("outputs/qwen38_27b_schema1115_two_stage/entities", out)

        dry_skip = subprocess.run(
            ["bash", str(submit), "--skip-relations", "--limit", "2", "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(dry_skip.returncode, 0, msg=dry_skip.stderr)
        self.assertIn("STAGE2_MODE      : skip", dry_skip.stdout)
        self.assertIn("kg40_qwen38_27b_ent_lora_only_smoke.json", dry_skip.stdout)


if __name__ == "__main__":
    unittest.main()
