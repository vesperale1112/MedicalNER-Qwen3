import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
INFERENCE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(INFERENCE_DIR))

import evaluate_kg40
import npu_generator
import run_semantic as inference
import schema_protocol as sp
from framework.evaluate import evaluate
from framework.formats import FORMAT, read_json


def make_options(output_path=None, run_dir=None, **changes):
    values = dict(
        output=str(output_path) if output_path is not None else None,
        run_dir=str(run_dir) if run_dir is not None else None,
        base_model="base",
        entity_adapter="entity",
        relation_adapter="relation",
        schema="v3.1.0",
        schema_workbook=str(sp.DEFAULT_V310_WORKBOOK),
        entity_variant="short_source",
        variant="short_canonical",
        short_chars=2400,
        max_input_tokens=8192,
        max_new_tokens=4096,
        batch_size=4,
        timeout_seconds=None,
        device="auto",
        attn_implementation="auto",
        strict_records=False,
        drop_invalid_records=False,
        resume=False,
        skip_failed=False,
        skip_weight_fingerprint=False,
        limit=None,
        run_suffix=None,
        do_sample=False,
        temperature=None,
        top_p=None,
        seed=None,
    )
    values.update(changes)
    return argparse.Namespace(**values)


class FakeV310Generator:
    batch_size = 4
    receipts = {
        "entities": {"variant": "short_source_complete_windows"},
        "relations": {"variant": "short_canonical"},
    }
    device_info = {"device": "npu", "attn_implementation": "sdpa"}
    sdpa_verification = {"recommended_attn_implementation": "sdpa", "patched": False}
    weight_verification = {"entities": {"npu_sha256": "a" * 64}, "relations": {"npu_sha256": "b" * 64}}

    def __init__(self, *, fail_call_index=None, emit_legacy_relation=False):
        self.calls = []
        self.fail_call_index = fail_call_index
        self.emit_legacy_relation = emit_legacy_relation

    def generate_many(self, prompts, stage, **kwargs):
        results = []
        for prompt in prompts:
            self.calls.append((stage, prompt))
            failed = self.fail_call_index is not None and len(self.calls) == self.fail_call_index
            if stage == "entities":
                completion = (
                    "Disease\tAlpha\tAlpha\n"
                    "Symptom\tbeta\tbeta\n"
                    "Assessment Dimension\tcognitive function\tcognitive function\n"
                )
            else:
                completion = (
                    "Symptom\tbeta\tis_symptom_of\tDisease\tAlpha\tAlpha has beta.\n"
                    "Assessment Dimension\tcognitive function\tassociated_with\tDisease\tAlpha\tAlpha impairs cognitive function.\n"
                )
                if self.emit_legacy_relation:
                    completion += "Symptom\tbeta\tis_core_symptom_of\tDisease\tAlpha\tAlpha has beta.\n"
            results.append({
                "completion_text": completion,
                "trace": {
                    "complete": not failed,
                    "eos_observed": not failed,
                    "budget_exhausted": False,
                    "deadline_exhausted": False,
                },
            })
        return results


class SchemaV310Tests(unittest.TestCase):
    def test_v310_schema_loads_from_workbook_with_expected_counts_and_prompts(self):
        spec = sp.load_v310_schema()
        self.assertEqual(spec.name, "v3.1.0")
        self.assertEqual(len(spec.entity_labels), 16)
        self.assertIn("Assessment Dimension", spec.entity_labels)
        self.assertEqual(len(spec.target_type_rules), 60)
        self.assertEqual(sum(len(v) for v in spec.target_type_rules.values()), 103)
        self.assertIn("recommended", spec.source_relations["Patient"])
        self.assertEqual(
            spec.target_type_rules[("Patient", "recommended")],
            ("Medication", "Treatment", "Treatment Plan"),
        )
        self.assertIn("therapeutically_indicated_for", spec.source_relations["Treatment Plan"])
        self.assertIn("recommended_for", spec.source_relations["Communication Strategy"])
        self.assertIn("associated_with", spec.source_relations["Assessment Dimension"])

        proto = sp.SchemaSemanticProtocol(spec)
        ent_prompt = proto.build_entity_prompt("Alpha has beta.")
        self.assertIn("Assessment Dimension", ent_prompt)
        self.assertIn("full_type<TAB>source_mention<TAB>full_name", ent_prompt)

        entities = [
            {"id": "e1", "label": "Disease", "name": "Alpha"},
            {"id": "e2", "label": "Symptom", "name": "beta"},
            {"id": "e3", "label": "Medication", "name": "DrugX"},
            {"id": "e4", "label": "Assessment Dimension", "name": "cognitive function"},
        ]
        rel_prompt = proto.build_relation_prompt("Alpha has beta.", entities, order="canonical")
        self.assertIn("Symptom: is_symptom_of; target types: Disease", rel_prompt)
        self.assertIn("Medication: therapeutically_indicated_for; target types: Symptom, Disease", rel_prompt)
        self.assertIn("Assessment Dimension: associated_with; target types: Disease", rel_prompt)
        self.assertNotIn("is_core_symptom_of", rel_prompt)
        self.assertNotIn("first_line_for", rel_prompt)

    def test_drop_invalid_records_keeps_valid_v310_lines_and_audits_legacy_lines(self):
        proto = sp.SchemaSemanticProtocol(sp.load_v310_schema())
        text = "Alpha has beta. Alpha impairs cognitive function."
        ent_parsed = proto.parse_entities(
            text,
            "Disease\tAlpha\tAlpha\nSymptom\tbeta\tbeta\nUnknownType\tfoo\tfoo\n",
            drop_invalid_records=True,
        )
        self.assertTrue(ent_parsed["valid"])
        self.assertEqual(len(ent_parsed["filtered_entities"]), 2)
        self.assertEqual(ent_parsed["dropped_record_count"], 1)
        self.assertEqual(ent_parsed["errors"][0]["value"], "UnknownType")

        rel_parsed = proto.parse_relations(
            text,
            ent_parsed["filtered_entities"],
            (
                "Symptom\tbeta\tis_symptom_of\tDisease\tAlpha\tAlpha has beta.\n"
                "Symptom\tbeta\tis_core_symptom_of\tDisease\tAlpha\tAlpha has beta.\n"
            ),
            drop_invalid_records=True,
        )
        self.assertTrue(rel_parsed["valid"])
        self.assertEqual(len(rel_parsed["filtered_relations"]), 1)
        self.assertEqual(rel_parsed["filtered_relations"][0]["relation"], "is_symptom_of")
        self.assertEqual(rel_parsed["dropped_record_count"], 1)

        strict_parsed = proto.parse_relations(
            text,
            ent_parsed["filtered_entities"],
            (
                "Symptom\tbeta\tis_symptom_of\tDisease\tAlpha\tAlpha has beta.\n"
                "Symptom\tbeta\tis_core_symptom_of\tDisease\tAlpha\tAlpha has beta.\n"
            ),
            drop_invalid_records=False,
        )
        self.assertFalse(strict_parsed["valid"])
        self.assertEqual(strict_parsed["filtered_relations"], [])


class InferenceWorkflowTests(unittest.TestCase):
    def test_scheme_a_output_dropped_diagnostics_and_resume_workflow(self):
        graph = {
            "entities": [
                {"id": "a", "label": "Disease", "name": "Alpha"},
                {"id": "b", "label": "Symptom", "name": "beta"},
                {"id": "c", "label": "Assessment Dimension", "name": "cognitive function"},
            ],
            "relations": [
                {"source": "b", "target": "a", "relation": "is_symptom_of"},
                {"source": "c", "target": "a", "relation": "associated_with"},
            ],
        }
        data = {
            "format": FORMAT,
            "dataset_id": "test-kg40",
            "kind": "pilot",
            "tasks": ["graph"],
            "records": [
                {"id": "doc1", "text": "Alpha has beta. Alpha impairs cognitive function.", "graph": graph},
                {
                    "id": "doc2",
                    "text": "Alpha has beta. Alpha impairs cognitive function.",
                    "graph": {
                        "entities": [{"id": "s", "label": "Disease", "name": "SECRET_GOLD"}],
                        "relations": [],
                    },
                },
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "kg40_medicalner_lora.json"
            run_dir = Path(tmp) / "kg40_medicalner_lora_run"

            # First run: doc1 succeeds (with 1 dropped legacy relation), doc2 fails entity generation (call #3).
            gen1 = FakeV310Generator(fail_call_index=3, emit_legacy_relation=True)
            loads = []
            res1 = inference.run_benchmark(
                data,
                make_options(output_path=out_json, run_dir=run_dir, resume=True),
                generator_factory=lambda a: (loads.append(a.base_model), gen1)[1],
            )
            self.assertEqual(loads, ["base"])
            self.assertEqual([r["status"] for r in res1["records"]], ["complete", "failed"])
            self.assertNotIn("SECRET_GOLD", json.dumps(gen1.calls))
            self.assertNotIn("SECRET_GOLD", json.dumps(res1))
            self.assertEqual(res1["schema_version"], "v3.1.0")
            self.assertEqual(
                res1["dropped_schema_records_summary"]["unknown_or_wrong_source_relations"],
                {"Symptom::is_core_symptom_of": 1},
            )
            self.assertTrue(out_json.is_file())
            self.assertTrue((run_dir / "progress.json").is_file())
            self.assertEqual(read_json(out_json), res1)

            # Evaluate directly with L1/L2/L3 benchmark framework
            metrics1 = evaluate(data, res1, ["graph", "graph_aligned", "graph_closure"])
            self.assertEqual(metrics1["prediction_status"], {"complete": 1, "failed": 1})
            self.assertEqual(metrics1["metrics"]["graph_relation"]["micro"]["tp"], 2)

            # Second run with --resume: doc1 is reused from cache, only doc2 is retried and succeeds.
            gen2 = FakeV310Generator(fail_call_index=None, emit_legacy_relation=False)
            res2 = inference.run_benchmark(
                data,
                make_options(output_path=out_json, run_dir=run_dir, resume=True),
                generator_factory=lambda a: gen2,
            )
            self.assertEqual(len(gen2.calls), 2)  # Only doc2's entity + relation calls!
            self.assertEqual([r["status"] for r in res2["records"]], ["complete", "complete"])
            self.assertEqual(res2["summary"]["complete_documents"], 2)

            # Third run with --resume: all complete -> generator_factory is NOT called at all,
            # and runtime_info from previous run is preserved!
            called = []
            res3 = inference.run_benchmark(
                data,
                make_options(output_path=out_json, run_dir=run_dir, resume=True),
                generator_factory=lambda a: called.append(a),
            )
            self.assertEqual(called, [])
            self.assertEqual(res3["runtime_info"]["device_info"]["device"], "npu")

            # Mismatched schema on --resume is rejected
            with self.assertRaisesRegex(ValueError, "schema mismatch"):
                inference.run_benchmark(
                    data,
                    make_options(output_path=out_json, run_dir=run_dir, schema="trained", resume=True),
                    generator_factory=lambda a: gen2,
                )

            # Mismatched decoding settings on --resume is rejected
            with self.assertRaisesRegex(ValueError, "decoding mismatch"):
                inference.run_benchmark(
                    data,
                    make_options(
                        output_path=out_json, run_dir=run_dir,
                        do_sample=True, temperature=0.6, top_p=0.9, seed=102, resume=True,
                    ),
                    generator_factory=lambda a: gen2,
                )

    def test_run_suffix_path_resolution_and_sampling_validation(self):
        out_path, run_dir = inference._resolve_paths(make_options(run_suffix="run2"))
        self.assertEqual(out_path.name, "kg40_medicalner_lora_run2.json")
        self.assertEqual(run_dir.name, "kg40_medicalner_lora_run2_run")
        out_path_dash, _ = inference._resolve_paths(make_options(run_suffix="_run3"))
        self.assertEqual(out_path_dash.name, "kg40_medicalner_lora_run3.json")
        with self.assertRaisesRegex(ValueError, "Invalid --run-suffix"):
            inference._resolve_paths(make_options(run_suffix="../evil"))

        with self.assertRaisesRegex(ValueError, "--temperature"):
            npu_generator.SemanticModelGenerator("base", "ent", "rel", do_sample=True, temperature=0.0)
        with self.assertRaisesRegex(ValueError, "--top-p"):
            npu_generator.SemanticModelGenerator("base", "ent", "rel", do_sample=True, temperature=0.6, top_p=1.5)

    def test_structured_source_runs_without_weights_and_does_not_claim_ner(self):
        data = {
            "format": FORMAT,
            "dataset_id": "icd",
            "kind": "pilot",
            "tasks": ["graph"],
            "records": [{"id": "icd", "text": '{"title": "Alpha", "code": "QA"}'}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.json"
            source.write_text(json.dumps(data), encoding="utf-8")
            run_dir = Path(tmp) / "run"
            subprocess.run(
                [sys.executable, str(INFERENCE_DIR / "run_semantic.py"),
                 "--input", str(source), "--run-dir", str(run_dir)],
                check=True, capture_output=True, text=True,
            )
            result = read_json(run_dir / "predictions.json")
            self.assertEqual(result["records"][0]["status"], "complete")
            self.assertEqual(result["records"][0]["source_type"], "structured_icd")
            self.assertEqual(result["tasks"], ["graph"])
            self.assertEqual(result["ner_unavailable_documents"], ["icd"])


class NpuGeneratorTests(unittest.TestCase):
    def test_real_medicalner_lora_manifests_pass_without_base_sha256_check(self):
        ent_dir = ROOT / "models" / "medicalner-lora" / "adapters" / "entity_short_complete_lr1e4_r16_e2"
        rel_dir = ROOT / "models" / "medicalner-lora" / "adapters" / "relation_short_canonical_complete_lr1e4_r16_e2"
        if not ent_dir.is_dir() or not rel_dir.is_dir():
            self.skipTest("models/medicalner-lora not present locally")
        ent_receipt = npu_generator.check_adapter_manifest(ent_dir, "entities")
        rel_receipt = npu_generator.check_adapter_manifest(rel_dir, "relations")
        self.assertEqual(ent_receipt["variant"], "short_source_complete_windows")
        self.assertEqual(rel_receipt["variant"], "short_canonical")
        with self.assertRaisesRegex(ValueError, "stage"):
            npu_generator.check_adapter_manifest(ent_dir, "relations")

    def test_npu_device_load_oom_retry_and_base_sha_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "Qwen3-8B"
            base_dir.mkdir()
            # Deliberately arbitrary config.json bytes that do NOT match base_input_sha256
            (base_dir / "config.json").write_text('{"model_type": "qwen3", "note": "different"}', encoding="utf-8")

            for stage, name, variant in (
                ("entities", "ent", "short_source_complete_windows"),
                ("relations", "rel", "short_canonical"),
            ):
                d = root / name
                d.mkdir()
                (d / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
                (d / "adapter_model.safetensors").write_bytes(b"fake-weights-" + stage.encode())
                files_sha = npu_generator.adapter_files_digest(d)
                (d / "training_manifest.json").write_text(json.dumps({
                    "contract": "semantic-text-v1",
                    "stage": stage,
                    "variant": variant,
                    "completed": True,
                    "smoke_only": False,
                    "base_input_sha256": "0" * 64,  # Mismatched on purpose; must be ignored!
                    "protocol_sha256": "f" * 64,    # Mismatched on purpose in v3.1.0 mode!
                    "adapter_files_sha256": files_sha,
                    "adapter_final_sha256": ("a" if stage == "entities" else "b") * 64,
                }), encoding="utf-8")

            cache_clears = []
            moved_to = []
            gen_batch_sizes = []

            class FakeTensor:
                def __init__(self, rows):
                    self.rows = [list(r) for r in rows]
                    self.shape = (len(self.rows), len(self.rows[0]) if self.rows else 0)
                def __len__(self):
                    return len(self.rows)
                def __getitem__(self, key):
                    row_sel, col_sel = key
                    return FakeTensor([r[col_sel] for r in self.rows[row_sel]])
                def tolist(self):
                    return [list(r) for r in self.rows]

            class FakeTokenizer:
                eos_token_id = 99
                pad_token_id = 0
                padding_side = "right"
                def apply_chat_template(self, messages, **kwargs):
                    assert kwargs["enable_thinking"] is False
                    return messages[0]["content"] + "</think>"
                def encode(self, text, **kwargs):
                    return [ord(c) for c in text]
                def decode(self, ids, **kwargs):
                    return "".join(chr(i) for i in ids)
                def __call__(self, texts, **kwargs):
                    rows = [self.encode(t) for t in texts]
                    w = max(map(len, rows))
                    class Batch(dict):
                        def to(self, dev): return self
                    return Batch(
                        input_ids=FakeTensor([[0] * (w - len(r)) + r for r in rows]),
                        attention_mask=FakeTensor([[0] * (w - len(r)) + [1] * len(r) for r in rows]),
                    )

            class FakeModel:
                device = "npu:0"
                config = SimpleNamespace(max_position_embeddings=40960)
                def __init__(self):
                    self.active = None
                def load_adapter(self, path, adapter_name, **kwargs):
                    pass
                def set_adapter(self, name):
                    self.active = name
                def to(self, dev):
                    moved_to.append(dev)
                    return self
                def eval(self):
                    return self
                def named_parameters(self):
                    return [("model.lora_A.entities.weight", SimpleNamespace())]
                def generate(self, input_ids, **kwargs):
                    gen_batch_sizes.append(len(input_ids))
                    if len(input_ids) > 1:
                        raise RuntimeError("NPU out of memory (aclrtMalloc failed)")
                    return FakeTensor([row + [65, 99] for row in input_ids.rows])

            fake_model = FakeModel()
            fake_torch = SimpleNamespace(
                __version__="2.6.0",
                bfloat16="bf16",
                inference_mode=nullcontext,
                isfinite=lambda p: SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: True)),
                cuda=SimpleNamespace(is_available=lambda: False),
                npu=SimpleNamespace(
                    is_available=lambda: True,
                    is_bf16_supported=lambda: True,
                    device_count=lambda: 1,
                    empty_cache=lambda: cache_clears.append("npu"),
                ),
            )
            fake_torch_npu = SimpleNamespace(__version__="2.6.0")
            fake_peft = SimpleNamespace(
                LoraConfig=object,
                PeftModel=SimpleNamespace(from_pretrained=lambda *a, **k: fake_model),
            )
            class FakeGenCfg:
                def __init__(self, **kw): self.__dict__.update(kw)
            fake_transformers = SimpleNamespace(
                AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: FakeTokenizer()),
                AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: fake_model),
                GenerationConfig=FakeGenCfg,
                StoppingCriteria=object,
                StoppingCriteriaList=list,
            )
            fake_npu_fa = SimpleNamespace(
                verify_and_patch_npu_sdpa=lambda **kw: {
                    "recommended_attn_implementation": "sdpa",
                    "patched": True,
                    "bool_mask_mode": "bool_to_float",
                    "gqa_mode": "native",
                }
            )

            with patch.dict(sys.modules, {
                "torch": fake_torch,
                "torch_npu": fake_torch_npu,
                "peft": fake_peft,
                "transformers": fake_transformers,
                "npu_flash_attn": fake_npu_fa,
            }), patch.object(
                npu_generator, "adapter_fingerprint",
                side_effect=lambda m, st: ("a" if st == "entities" else "b") * 64,
            ):
                gen = npu_generator.SemanticModelGenerator(
                    base_dir, root / "ent", root / "rel",
                    max_input_tokens=100, max_new_tokens=4, batch_size=2, device="auto",
                )
                self.assertEqual(gen.device_type, "npu")
                self.assertEqual(moved_to, ["npu"])
                self.assertEqual(gen.attn_implementation, "sdpa")
                self.assertEqual(gen.weight_verification["entities"]["npu_sha256"], "a" * 64)
                outs = gen.generate_many(["p1", "p2"], "entities")
                self.assertTrue(all(o["trace"]["complete"] for o in outs))
                self.assertEqual(gen_batch_sizes, [2, 1, 1])
                self.assertEqual(cache_clears, ["npu"])

    def test_compat_lora_config_filters_only_inert_unknown_fields(self):
        class OldLoraConfig:
            def __init__(self, r=8, lora_alpha=16, target_modules=None):
                self.r = r
                self.lora_alpha = lora_alpha
                self.target_modules = target_modules

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "adapter_config.json").write_text(json.dumps({
                "r": 16,
                "lora_alpha": 32,
                "target_modules": ["q_proj"],
                "qalora_group_size": 16,
                "use_qalora": False,
                "target_parameters": None,
                "trainable_token_indices": None,
            }), encoding="utf-8")
            cfg = npu_generator._build_compat_lora_config(d, OldLoraConfig)
            self.assertEqual(cfg.r, 16)
            self.assertEqual(cfg.lora_alpha, 32)

            (d / "adapter_config.json").write_text(json.dumps({
                "r": 16,
                "use_qalora": True,
            }), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "peft==0.17.1"):
                npu_generator._build_compat_lora_config(d, OldLoraConfig)

    def test_evaluate_kg40_script_runs_end_to_end_on_codex_predictions(self):
        codex_path = ROOT / "benchmarks" / "examples" / "kg40_codex_v3.1.json"
        if not codex_path.is_file():
            self.skipTest("kg40_codex_v3.1.json not present")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "eval_json"
            md_path = Path(tmp) / "summary.md"
            summary = evaluate_kg40.evaluate_all(codex_path, out_dir, md_path)
            self.assertGreaterEqual(len(summary["rows"]), 5)
            self.assertTrue(md_path.is_file())
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("裁决金标", md_text)
            self.assertIn("DHY", md_text)
            self.assertIn("GPT-6.1-sol", md_text)


if __name__ == "__main__":
    unittest.main()
