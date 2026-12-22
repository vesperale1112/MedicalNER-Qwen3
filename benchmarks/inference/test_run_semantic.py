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

    def test_imported_schema1115_adapters_pass_manifest_verification(self):
        import model_profiles as mp

        imported_root = ROOT / "outputs" / "imported_adapters"
        if not imported_root.is_dir():
            self.skipTest("outputs/imported_adapters not present locally")
        for profile_name in ("qwen3-8b-v2-ep1", "qwen3-8b-v2-ep2", "qwen35-9b-ep1", "qwen35-9b-ep2"):
            prof = mp.get_profile(profile_name)
            ent_dir = Path(prof.entity_adapter)
            rel_dir = Path(prof.relation_adapter)
            if not ent_dir.is_dir() or not rel_dir.is_dir():
                self.skipTest(f"Adapters for {profile_name} not present locally")
            ent_receipt = npu_generator.check_adapter_manifest(ent_dir, "entities")
            rel_receipt = npu_generator.check_adapter_manifest(rel_dir, "relations")
            self.assertEqual(ent_receipt["variant"], "short_source_complete_windows")
            self.assertEqual(rel_receipt["variant"], "short_canonical")
            self.assertEqual(ent_receipt["schema_version"], "medical-kg-extraction-schema1115")
            self.assertEqual(rel_receipt["schema_version"], "medical-kg-extraction-schema1115")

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
                # Inert PEFT 0.18–0.22 fields emitted by Qwen3-8B v2_fixed & Qwen3.5-9B adapters
                "alora_invocation_tokens": None,
                "arrow_config": None,
                "astra_config": None,
                "ensure_weight_tying": False,
                "kasa_config": None,
                "lora_ga_config": None,
                "monteclora_config": None,
                "use_bdlora": None,
                "velora_config": None,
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


class MultiModelProfileAndProtocolTests(unittest.TestCase):
    def test_profile_registry_and_output_stems(self):
        import model_profiles as mp

        q3 = mp.get_profile("qwen3-8b")
        q38 = mp.get_profile("qwen38")
        q4 = mp.get_profile("qwen4-35b-a3b")
        self.assertEqual(q3.image_tag, "v2.0")
        self.assertEqual(q3.npu_count, 1)
        self.assertEqual(q3.lora_output_stem, "kg40_medicalner_lora")

        self.assertEqual(q38.name, "qwen38-27b")
        self.assertEqual(q38.image_tag, "v3.0")
        self.assertEqual(q38.npu_count, 2)
        self.assertEqual(q38.short_chars, 3200)
        self.assertEqual(q38.window_overlap, 600)
        self.assertTrue(q38.npu_fast_delta_rule)
        self.assertEqual(q38.output_stem("lora"), "kg40_qwen38_27b_two_stage_lora")
        self.assertEqual(q38.output_stem("base"), "kg40_qwen38_27b_base")

        self.assertEqual(q4.name, "qwen4-35b")
        self.assertEqual(q4.image_tag, "v4.0")
        self.assertEqual(q4.npu_count, 2)
        self.assertEqual(q4.short_chars, 3200)
        self.assertEqual(q4.window_overlap, 600)
        self.assertTrue(q4.trust_remote_code)
        self.assertTrue(q4.ple_cpu_offload)
        self.assertTrue(q4.use_qwen4_encoding)
        self.assertEqual(q4.experts_implementation, "grouped_mm")
        self.assertEqual(q4.output_stem("lora"), "kg40_qwen4_35b_two_stage_lora")
        self.assertEqual(q4.output_stem("base"), "kg40_qwen4_35b_base")

        q3_v2_ep1 = mp.get_profile("qwen3-8b-v2-ep1")
        q3_v2_ep2 = mp.get_profile("qwen3-8b-v2")
        q35_ep1 = mp.get_profile("qwen3.5-9b-ep1")
        q35_ep2 = mp.get_profile("qwen35-9b")
        self.assertEqual(q3_v2_ep1.name, "qwen3-8b-v2-ep1")
        self.assertEqual(q3_v2_ep2.name, "qwen3-8b-v2-ep2")
        self.assertEqual(q3_v2_ep2.image_tag, "v3.0")
        self.assertEqual(q3_v2_ep2.npu_count, 1)
        self.assertEqual(q3_v2_ep2.prompt_style, "schema1115")
        self.assertEqual(q3_v2_ep2.short_chars, 3200)
        self.assertEqual(q3_v2_ep2.window_overlap, 600)
        self.assertEqual(q3_v2_ep2.output_stem("lora"), "kg40_qwen3_8b_schema1115_v2_fixed_ep2")
        self.assertEqual(q35_ep1.name, "qwen35-9b-ep1")
        self.assertEqual(q35_ep2.name, "qwen35-9b-ep2")
        self.assertEqual(q35_ep2.image_tag, "v3.0")
        self.assertEqual(q35_ep2.npu_count, 1)
        self.assertTrue(q35_ep2.npu_fast_delta_rule)
        self.assertEqual(q35_ep1.output_stem("lora"), "kg40_qwen35_9b_schema1115_v2_ep1")
        self.assertEqual(q35_ep2.output_stem("lora"), "kg40_qwen35_9b_schema1115_v2_ep2")
        self.assertEqual(q35_ep2.output_stem("base"), "kg40_qwen35_9b_base")

    def test_schema1115_prompt_style_loads_18_types_and_formats_both_stages(self):
        s1115 = sp.load_schema("schema1115")
        self.assertEqual(len(s1115.entity_labels), 18)
        self.assertIn("Prognosis", s1115.entity_labels)

        v310 = sp.load_schema("v3.1.0")
        proto = sp.SchemaSemanticProtocol(v310, prompt_style="schema1115")
        ent_prompt = proto.build_entity_prompt("Lithium treats bipolar disorder.", {"source_type": "free_text"})
        self.assertIn("Schema: medical-kg-extraction-v3.1.0; authority source SHA256:", ent_prompt)
        self.assertIn("For research_article input, clinical entity names must come from the Abstract", ent_prompt)
        self.assertNotIn("Prognosis", ent_prompt)

        ents = [
            {"id": "e1", "label": "Medication", "name": "Lithium"},
            {"id": "e2", "label": "Disease", "name": "bipolar disorder"},
        ]
        rel_prompt = proto.build_relation_prompt("Lithium treats bipolar disorder.", ents, {"source_type": "free_text"}, "canonical")
        self.assertIn("Schema: medical-kg-extraction-v3.1.0; authority source SHA256:", rel_prompt)
        self.assertIn("Medication\tLithium", rel_prompt)
        self.assertIn("Disease\tbipolar disorder", rel_prompt)

    def test_base_stage1_and_stage2_sanitization_and_fault_tolerance(self):
        proto = sp.SchemaSemanticProtocol(sp.load_schema("v3.1.0"), prompt_style="schema1115")
        text = "Esketamine nasal spray treats treatment-resistant depression (TRD) and may cause nausea."
        raw_ent = (
            "<think>silent reasoning should be stripped</think>\n"
            "```tsv\n"
            "ENTITY RECORDS:\n"
            "full_type\tsource_mention\tfull_name\n"
            "\n"
            "Medication\tEsketamine nasal spray\tEsketamine nasal spray\n"
            "Disease\ttreatment-resistant depression (TRD)\ttreatment-resistant depression (TRD)\n"
            "Prognosis\tremission\tremission\n"
            "Some trailing prose line.\n"
            "```\n"
        )
        ent_parsed = proto.parse_entities(
            text, raw_ent, {"source_type": "free_text"},
            drop_invalid_records=True, sanitize_base_output=True,
        )
        self.assertTrue(ent_parsed["valid"])
        self.assertEqual(len(ent_parsed["filtered_entities"]), 2)
        self.assertEqual(ent_parsed["dropped_record_count"], 2)  # Prognosis + trailing prose
        san_ent = ent_parsed["base_output_sanitization"]
        self.assertEqual(san_ent["think_blocks_stripped"], 1)
        self.assertEqual(san_ent["fences_stripped"], 2)
        self.assertEqual(san_ent["header_lines_removed"], 1)
        self.assertEqual(san_ent["prefix_lines_removed"], 1)

        raw_rel = (
            "```tsv\n"
            "RELATION RECORDS:\n"
            "source_type\tsource_name\trelation_label\ttarget_type\ttarget_name\tevidence_text\n"
            "Medication\tEsketamine nasal spray\ttherapeutically_indicated_for\tDisease\ttreatment-resistant depression (TRD)\t"
            "Esketamine nasal spray treats treatment-resistant depression (TRD)\n"
            "NONE\n"
            "```\n"
        )
        rel_parsed = proto.parse_relations(
            text, ent_parsed["filtered_entities"], raw_rel, {"source_type": "free_text"},
            drop_invalid_records=True, sanitize_base_output=True,
        )
        self.assertTrue(rel_parsed["valid"])
        self.assertEqual(len(rel_parsed["filtered_relations"]), 1)
        self.assertEqual(rel_parsed["base_output_sanitization"]["none_lines_removed"], 1)

    def test_base_mode_preserves_stage1_entities_on_stage2_failure_while_lora_is_strict(self):
        proto = sp.SchemaSemanticProtocol(sp.load_schema("v3.1.0"), prompt_style="schema1115")
        text = "Cariprazine treats bipolar I disorder."

        class DualModeMock:
            batch_size = 2
            receipts = {"entities": {"variant": "short_source_complete_windows"}}

            def __init__(self):
                self.prompts_seen = []

            def generate_many(self, prompts, stage, *, deadline=None, use_adapter=True):
                for p in prompts:
                    self.prompts_seen.append((stage, use_adapter, p))
                if stage == "entities":
                    return [{
                        "completion_text": "Medication\tCariprazine\tCariprazine\nDisease\tbipolar I disorder\tbipolar I disorder\n",
                        "trace": {"complete": True, "eos_observed": True, "budget_exhausted": False, "deadline_exhausted": False},
                    } for _ in prompts]
                return [{
                    "completion_text": "truncated",
                    "trace": {"complete": False, "eos_observed": False, "budget_exhausted": True, "deadline_exhausted": False, "error": "missing_eos"},
                } for _ in prompts]

        gen = DualModeMock()
        doc_base = sp.run_document_with_schema(
            text, {"source_type": "free_text"}, gen, proto,
            short_chars=3200, window_overlap=600, adapter_mode="base",
        )
        self.assertTrue(doc_base["trace"]["entity_complete"])
        self.assertEqual(doc_base["trace"]["relation_status"], "failed")
        self.assertTrue(doc_base["trace"]["document_status_complete"])
        self.assertEqual(len(doc_base["filtered_graph"]["entities"]), 2)

        doc_lora = sp.run_document_with_schema(
            text, {"source_type": "free_text"}, gen, proto,
            short_chars=3200, window_overlap=600, adapter_mode="lora",
        )
        self.assertFalse(doc_lora["trace"]["document_status_complete"])

        # Exact prompt identity between base and lora!
        base_ent_prompt = [p for st, ua, p in gen.prompts_seen if st == "entities" and not ua][0]
        lora_ent_prompt = [p for st, ua, p in gen.prompts_seen if st == "entities" and ua][0]
        base_rel_prompt = [p for st, ua, p in gen.prompts_seen if st == "relations" and not ua][0]
        lora_rel_prompt = [p for st, ua, p in gen.prompts_seen if st == "relations" and ua][0]
        self.assertEqual(base_ent_prompt, lora_ent_prompt)
        self.assertEqual(base_rel_prompt, lora_rel_prompt)


class DualModeAndArchitectureTests(unittest.TestCase):
    def test_adapter_fingerprint_matches_both_qwen38_and_qwen4_trainers(self):
        q38_scripts = ROOT / "experiments" / "qwen38_27b_schema1115_two_stage" / "scripts"
        q4_scripts = ROOT / "experiments" / "qwen4_35b_schema1115_two_stage" / "scripts"
        for d in (q38_scripts, q4_scripts):
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
        import train_qwen38_npu
        import train_qwen4_npu

        class FakeParam:
            def __init__(self, shape, raw_bytes):
                self.shape = shape
                self._bytes = raw_bytes
            def detach(self): return self
            def float(self): return self
            def cpu(self): return self
            def contiguous(self): return self
            def numpy(self): return self
            def tobytes(self): return self._bytes

        sd = {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": FakeParam((4, 8), b"\x01\x02" * 16),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": FakeParam((8, 4), b"\x03\x04" * 16),
        }
        fp_q38 = train_qwen38_npu.state_dict_adapter_fingerprint(sd)
        fp_q4 = train_qwen4_npu.state_dict_adapter_fingerprint(sd)

        class FakeModel:
            def named_parameters(self):
                return [
                    ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.entities.weight", FakeParam((4, 8), b"\x01\x02" * 16)),
                    ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.entities.weight", FakeParam((8, 4), b"\x03\x04" * 16)),
                ]

        fp_infer = npu_generator.adapter_fingerprint(FakeModel(), "entities")
        self.assertEqual(fp_infer, fp_q38)
        self.assertEqual(fp_infer, fp_q4)

    def test_qwen4_load_ple_offload_balanced_dispatch_direct_encoding_and_disable_adapter(self):
        from contextlib import contextmanager

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "Qwen4-35B-A3B"
            base_dir.mkdir()
            (base_dir / "config.json").write_text('{"model_type": "qwen4_moe"}', encoding="utf-8")

            for stage, name, variant in (
                ("entities", "ent", "short_source_complete_windows"),
                ("relations", "rel", "short_canonical"),
            ):
                d = root / name
                d.mkdir()
                (d / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
                (d / "adapter_model.safetensors").write_bytes(b"qwen4-" + stage.encode())
                files_sha = npu_generator.adapter_files_digest(d)
                (d / "training_manifest.json").write_text(json.dumps({
                    "contract": "semantic-text-v1",
                    "stage": stage,
                    "variant": variant,
                    "completed": True,
                    "smoke_only": False,
                    "adapter_files_sha256": files_sha,
                    "adapter_final_sha256": ("1" if stage == "entities" else "2") * 64,
                }), encoding="utf-8")

            events = []
            model_load_kwargs = {}
            tok_load_kwargs = {}

            class FakeTensor:
                def __init__(self, rows):
                    self.rows = [list(r) for r in rows]
                    self.shape = (len(self.rows), len(self.rows[0]) if self.rows else 0)
                def __len__(self): return len(self.rows)
                def to(self, dev):
                    self.dev = dev
                    return self
                def __getitem__(self, key):
                    row_sel, col_sel = key
                    return FakeTensor([r[col_sel] for r in self.rows[row_sel]])
                def tolist(self): return [list(r) for r in self.rows]

            class FakeQwen4Tokenizer:
                eos_token = "<|im_end|>"
                eos_token_id = 248046
                pad_token = "<|endoftext|>"
                pad_token_id = 248044
                padding_side = "right"
                def apply_chat_template(self, messages, **kwargs):
                    assert kwargs["enable_thinking"] is False
                    text = messages[0]["content"] + "</think>\n\n"
                    if kwargs.get("tokenize"):
                        return [ord(c) for c in text]
                    return text
                def encode(self, text, **kwargs):
                    return [ord(c) for c in text]
                def decode(self, ids, **kwargs):
                    return "".join(chr(i) for i in ids)

            class FakeQwen4Model:
                config = SimpleNamespace(
                    use_cache=False,
                    pad_token_id=None,
                    text_config=SimpleNamespace(max_position_embeddings=262144, use_cache=False, pad_token_id=None),
                )
                hf_device_map = {"model.embed_tokens": 0, "model.layers.0": 0, "model.layers.20": 1}
                def __init__(self):
                    self.active = None
                    self.disabled = False
                def get_input_embeddings(self):
                    return SimpleNamespace(weight=SimpleNamespace(device="npu:0"))
                def named_modules(self): return []
                def named_parameters(self):
                    return [("model.lora_A.entities.weight", SimpleNamespace())]
                def parameters(self): return []
                def buffers(self): return []
                def load_adapter(self, path, adapter_name, **kwargs):
                    events.append(("load_adapter", adapter_name))
                def set_adapter(self, name):
                    self.active = name
                    events.append(("set_adapter", name))
                @contextmanager
                def disable_adapter(self):
                    self.disabled = True
                    events.append(("disable_adapter_enter", None))
                    try:
                        yield
                    finally:
                        self.disabled = False
                        events.append(("disable_adapter_exit", None))
                def eval(self):
                    events.append(("eval", None))
                    return self
                def generate(self, input_ids, attention_mask=None, **kwargs):
                    if "use_model_defaults" in kwargs:
                        raise ValueError(
                            "The following model_kwargs are not used by the model: ['use_model_defaults']"
                        )
                    events.append(("generate", self.disabled, self.active, input_ids.shape))
                    # Verify left padding used pad_token_id=248044 and eos_token_id=248046
                    assert kwargs["generation_config"].eos_token_id == 248046
                    assert kwargs["generation_config"].pad_token_id == 248044
                    return FakeTensor([row + [66, 248046] for row in input_ids.rows])

            fake_model = FakeQwen4Model()
            fake_torch = SimpleNamespace(
                __version__="2.10.0",
                bfloat16="bf16",
                long="int64",
                tensor=lambda rows, dtype=None: FakeTensor(rows),
                inference_mode=nullcontext,
                isfinite=lambda p: SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: True)),
                cuda=SimpleNamespace(is_available=lambda: False),
                npu=SimpleNamespace(
                    is_available=lambda: True,
                    is_bf16_supported=lambda: True,
                    device_count=lambda: 2,
                    set_device=lambda idx: None,
                    mem_get_info=lambda idx: (int(60.5 * 1024**3), int(64 * 1024**3)),
                    empty_cache=lambda: None,
                ),
            )
            class FakeGenCfg:
                def __init__(self, **kw): self.__dict__.update(kw)

            def fake_from_pretrained_model(path, **kw):
                model_load_kwargs.update(kw)
                return fake_model

            def fake_from_pretrained_tok(path, **kw):
                tok_load_kwargs.update(kw)
                return FakeQwen4Tokenizer()

            fake_transformers = SimpleNamespace(
                __version__="5.27.0",
                AutoTokenizer=SimpleNamespace(from_pretrained=fake_from_pretrained_tok),
                AutoModelForCausalLM=SimpleNamespace(from_pretrained=fake_from_pretrained_model),
                GenerationConfig=FakeGenCfg,
                StoppingCriteria=object,
                StoppingCriteriaList=list,
            )
            fake_peft = SimpleNamespace(
                LoraConfig=object,
                PeftModel=SimpleNamespace(from_pretrained=lambda *a, **k: (events.append(("peft_first", k.get("adapter_name"))), fake_model)[1]),
            )
            fake_npu_fa = SimpleNamespace(
                verify_and_patch_npu_sdpa=lambda **kw: {
                    "recommended_attn_implementation": "sdpa",
                    "patched": False,
                    "bool_mask_mode": "native",
                    "gqa_mode": "native",
                }
            )

            q4_scripts = ROOT / "experiments" / "qwen4_35b_schema1115_two_stage" / "scripts"
            if str(q4_scripts) not in sys.path:
                sys.path.insert(0, str(q4_scripts))
            import train_qwen4_npu

            with patch.dict(sys.modules, {
                "torch": fake_torch,
                "torch_npu": SimpleNamespace(__version__="2.10.0.post4"),
                "peft": fake_peft,
                "transformers": fake_transformers,
                "npu_flash_attn": fake_npu_fa,
            }), patch.object(
                train_qwen4_npu, "offload_ple_embedding_to_cpu",
                return_value={"offloaded": True, "offloaded_gb": 38.15, "sample_modules": ["model.layers.2.ple"]},
            ), patch.object(
                npu_generator, "_dispatch_model_balanced",
                return_value=(fake_model, {"backbone_param_gb": 65.3, "balanced_max_memory": {0: "35GiB", 1: "35GiB"}}),
            ), patch.object(
                npu_generator, "adapter_fingerprint",
                side_effect=lambda m, st: ("1" if st == "entities" else "2") * 64,
            ):
                gen = npu_generator.SemanticModelGenerator(
                    base_dir, root / "ent", root / "rel",
                    model_profile="qwen4-35b", max_input_tokens=100, max_new_tokens=4, batch_size=2, device="npu",
                )
                self.assertTrue(tok_load_kwargs["trust_remote_code"])
                self.assertTrue(model_load_kwargs["trust_remote_code"])
                self.assertEqual(model_load_kwargs["experts_implementation"], "grouped_mm")
                self.assertEqual(model_load_kwargs["dtype"], "bf16")
                self.assertTrue(gen.use_qwen4_encoding)
                self.assertTrue(gen.is_sharded)
                self.assertEqual(gen.ple_offload_report["offloaded_gb"], 38.15)
                self.assertTrue(fake_model.config.use_cache)

                # LoRA generation
                out_lora = gen.generate_many(["short", "longer prompt"], "entities", use_adapter=True)
                self.assertTrue(all(o["trace"]["complete"] for o in out_lora))
                self.assertEqual(out_lora[0]["trace"]["adapter_mode"], "lora:entities")

                # Base generation via disable_adapter() on same loaded model
                out_base = gen.generate_many(["short"], "entities", use_adapter=False)
                self.assertTrue(out_base[0]["trace"]["complete"])
                self.assertEqual(out_base[0]["trace"]["adapter_mode"], "base:no_adapter")
                self.assertIn(("disable_adapter_enter", None), events)
                self.assertIn(("disable_adapter_exit", None), events)

    def test_serial_both_mode_loads_model_once_and_runs_lora_then_base_with_same_prompts(self):
        data = {
            "format": FORMAT,
            "dataset_id": "test-both",
            "kind": "pilot",
            "tasks": ["graph"],
            "records": [
                {"id": "d1", "text": "Lithium treats bipolar disorder.", "graph": {"entities": [], "relations": []}},
                {"id": "d2", "text": "Esketamine treats depression.", "graph": {"entities": [], "relations": []}},
            ],
        }

        class SharedMockGen:
            batch_size = 2
            device_info = {"device": "npu", "device_count": 2, "profile": "qwen4-35b"}
            sdpa_verification = {"recommended_attn_implementation": "sdpa", "patched": False}
            ple_offload_report = {"offloaded": True, "offloaded_gb": 38.15}
            receipts = {"entities": {"variant": "short_source_complete_windows"}, "relations": {"variant": "short_canonical"}}
            weight_verification = {"entities": {"device_sha256": "1" * 64}, "relations": {"device_sha256": "2" * 64}}

            def __init__(self):
                self.calls = []
                self.cache_clears = 0

            def clear_cache(self):
                self.cache_clears += 1

            def generate_many(self, prompts, stage, *, deadline=None, use_adapter=True):
                self.calls.append((stage, use_adapter, list(prompts)))
                out = []
                for p in prompts:
                    if stage == "entities":
                        if "Lithium" in p:
                            txt = "Medication\tLithium\tLithium\nDisease\tbipolar disorder\tbipolar disorder\n"
                        else:
                            txt = "Medication\tEsketamine\tEsketamine\nDisease\tdepression\tdepression\n"
                        if not use_adapter:
                            txt = "```tsv\n" + txt + "```\n"
                    else:
                        if "Lithium" in p:
                            txt = "Medication\tLithium\ttherapeutically_indicated_for\tDisease\tbipolar disorder\tLithium treats bipolar disorder.\n"
                        else:
                            txt = "Medication\tEsketamine\ttherapeutically_indicated_for\tDisease\tdepression\tEsketamine treats depression.\n"
                    out.append({
                        "completion_text": txt,
                        "trace": {"complete": True, "eos_observed": True, "budget_exhausted": False, "deadline_exhausted": False},
                    })
                return out

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            lora_out = tmp_dir / "kg40_qwen4_35b_two_stage_lora.json"
            base_out = tmp_dir / "kg40_qwen4_35b_base.json"
            args = inference.build_arg_parser().parse_args([
                "--profile", "qwen4-35b",
                "--mode", "both",
                "--lora-output", str(lora_out),
                "--base-output", str(base_out),
                "--resume",
            ])
            inference.apply_profile_defaults(args)

            loads = []
            shared = SharedMockGen()
            results = inference.run_multi_mode_benchmark(
                data, args, generator_factory=lambda a: (loads.append(a.profile), shared)[1]
            )
            self.assertEqual(loads, ["qwen4-35b"])  # Model loaded ONCE for both LoRA and Base!
            self.assertEqual(shared.cache_clears, 2)
            self.assertEqual(results["lora"]["adapter_mode"], "lora")
            self.assertEqual(results["base"]["adapter_mode"], "base")
            self.assertEqual(results["lora"]["summary"]["complete_documents"], 2)
            self.assertEqual(results["base"]["summary"]["complete_documents"], 2)
            self.assertEqual(results["base"]["dropped_schema_records_summary"]["base_output_sanitization"]["fences_stripped"], 4)
            self.assertTrue(lora_out.is_file() and base_out.is_file())

            # Verify LoRA and Base received byte-identical Stage 1 and Stage 2 prompts
            lora_prompts = [(st, ps) for st, ua, ps in shared.calls if ua]
            base_prompts = [(st, ps) for st, ua, ps in shared.calls if not ua]
            self.assertEqual(lora_prompts, base_prompts)

            # Second --resume run should load NO model at all
            loads_resume = []
            inference.run_multi_mode_benchmark(
                data, args, generator_factory=lambda a: loads_resume.append(a)
            )
            self.assertEqual(loads_resume, [])

    def test_compare_kg40_models_end_to_end_with_delta_gains(self):
        import compare_kg40_models

        codex_path = ROOT / "benchmarks" / "examples" / "kg40_codex_v3.1.json"
        gold_path = ROOT / "benchmarks" / "examples" / "kg40_adjudicated_gold_v3.1.json"
        if not (codex_path.is_file() and gold_path.is_file()):
            self.skipTest("KG40 example files not present")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Use codex_v3.1 as mock "base" and gold_v3.1 as mock "lora" to verify ΔF1 > 0
            entries = [
                ("qwen4_35b_base", "Qwen4-35B-A3B (Base, no LoRA)", codex_path),
                ("qwen4_35b_lora", "Qwen4-35B-A3B (Two-Stage LoRA)", gold_path),
            ]
            md_path = tmp_dir / "kg40_model_comparison.md"
            json_path = tmp_dir / "kg40_model_comparison.json"
            report = compare_kg40_models.compare_models(
                entries,
                result_root=tmp_dir / "result",
                comparison_md_path=md_path,
                comparison_json_path=json_path,
            )
            self.assertTrue(md_path.is_file() and json_path.is_file())
            self.assertEqual(len(report["lora_vs_base_deltas"]), 1)
            self.assertGreater(report["lora_vs_base_deltas"][0]["ent_l2_delta"], 0.0)
            self.assertGreater(report["lora_vs_base_deltas"][0]["rel_l3_delta"], 0.0)
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("KG40 多模型评测横向对比汇总", md_text)
            self.assertIn("Qwen4-35B-A3B (Base, no LoRA)", md_text)
            self.assertIn("Qwen4-35B-A3B (Two-Stage LoRA)", md_text)
            self.assertIn("LoRA 微调相对纯基模的收益", md_text)

    def test_shell_scripts_syntax_and_dry_run_profiles(self):
        for name in ("run_kg40_npu.sh", "submit_kg40_npu.sh"):
            script = INFERENCE_DIR / name
            proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=f"bash -n failed for {name}: {proc.stderr}")

        submit = INFERENCE_DIR / "submit_kg40_npu.sh"

        # Qwen4-35B-A3B default (2x NPU, v4.0, serial both)
        dry_q4 = subprocess.run(
            ["bash", str(submit), "--profile", "qwen4-35b", "--dry-run"],
            capture_output=True, text=True,
        )
        self.assertEqual(dry_q4.returncode, 0, msg=dry_q4.stderr)
        self.assertIn(":v4.0", dry_q4.stdout)
        self.assertIn("NPU=2, CPU=40, MEM=240G", dry_q4.stdout)
        self.assertIn("PROFILE / MODE   : qwen4-35b / both", dry_q4.stdout)
        self.assertIn("experts=grouped_mm, ple_offload=1, delta_rule=0", dry_q4.stdout)
        self.assertIn("benchmarks/predictions/kg40_qwen4_35b_two_stage_lora.json", dry_q4.stdout)
        self.assertIn("benchmarks/predictions/kg40_qwen4_35b_base.json", dry_q4.stdout)
        self.assertIn(".JOB.log", dry_q4.stdout)

        # Qwen4-35B-A3B 4x NPU scale-up
        dry_q4_4 = subprocess.run(
            ["bash", str(submit), "--profile", "qwen4-35b", "--npu-count", "4", "--dry-run"],
            capture_output=True, text=True,
        )
        self.assertEqual(dry_q4_4.returncode, 0, msg=dry_q4_4.stderr)
        self.assertIn("NPU=4, CPU=80, MEM=480G", dry_q4_4.stdout)

        # Qwen3.8-27B default (2x NPU, v3.0, serial both)
        dry_q38 = subprocess.run(
            ["bash", str(submit), "--profile", "qwen38-27b", "--dry-run"],
            capture_output=True, text=True,
        )
        self.assertEqual(dry_q38.returncode, 0, msg=dry_q38.stderr)
        self.assertIn(":v3.0", dry_q38.stdout)
        self.assertIn("NPU=2, CPU=40, MEM=240G", dry_q38.stdout)
        self.assertIn("PROFILE / MODE   : qwen38-27b / both", dry_q38.stdout)
        self.assertIn("experts=auto, ple_offload=0, delta_rule=1", dry_q38.stdout)
        self.assertIn("benchmarks/predictions/kg40_qwen38_27b_two_stage_lora.json", dry_q38.stdout)
        self.assertIn("benchmarks/predictions/kg40_qwen38_27b_base.json", dry_q38.stdout)

        # Backward compatibility: legacy Qwen3-8B invocation without --profile
        dry_q3 = subprocess.run(
            ["bash", str(submit), "--suffix", "run2", "--dry-run"],
            capture_output=True, text=True,
        )
        self.assertEqual(dry_q3.returncode, 0, msg=dry_q3.stderr)
        self.assertIn(":v2.0", dry_q3.stdout)
        self.assertIn("NPU=1, CPU=20, MEM=120G", dry_q3.stdout)
        self.assertIn("PROFILE / MODE   : qwen3-8b / lora", dry_q3.stdout)
        self.assertIn("benchmarks/predictions/kg40_medicalner_lora_run2.json", dry_q3.stdout)

        # Imported Qwen3-8B Schema 1115 v2_fixed ep2 (1x NPU, v3.0, schema1115 3200/600)
        dry_q3_v2 = subprocess.run(
            ["bash", str(submit), "--profile", "qwen3-8b-v2-ep2", "--dry-run"],
            capture_output=True, text=True,
        )
        self.assertEqual(dry_q3_v2.returncode, 0, msg=dry_q3_v2.stderr)
        self.assertIn(":v3.0", dry_q3_v2.stdout)
        self.assertIn("NPU=1, CPU=20, MEM=120G", dry_q3_v2.stdout)
        self.assertIn("PROFILE / MODE   : qwen3-8b-v2-ep2 / lora", dry_q3_v2.stdout)
        self.assertIn("outputs/imported_adapters/qwen3_8b_schema1115_v2_fixed_ep2/entities", dry_q3_v2.stdout)
        self.assertIn("benchmarks/predictions/kg40_qwen3_8b_schema1115_v2_fixed_ep2.json", dry_q3_v2.stdout)

        # Imported Qwen3.5-9B Schema 1115 v2 ep1 (1x NPU, v3.0, DeltaNet patch enabled)
        dry_q35 = subprocess.run(
            ["bash", str(submit), "--profile", "qwen35-9b-ep1", "--dry-run"],
            capture_output=True, text=True,
        )
        self.assertEqual(dry_q35.returncode, 0, msg=dry_q35.stderr)
        self.assertIn(":v3.0", dry_q35.stdout)
        self.assertIn("NPU=1, CPU=20, MEM=120G", dry_q35.stdout)
        self.assertIn("PROFILE / MODE   : qwen35-9b-ep1 / lora", dry_q35.stdout)
        self.assertIn("delta_rule=1", dry_q35.stdout)
        self.assertIn("outputs/imported_adapters/qwen35_9b_schema1115_v2_ep1/entities", dry_q35.stdout)
        self.assertIn("benchmarks/predictions/kg40_qwen35_9b_schema1115_v2_ep1.json", dry_q35.stdout)

    def test_supports_use_model_defaults_unwraps_peft_and_rejects_var_keyword_only(self):
        class TransformersV5Base:
            def generate(self, inputs=None, generation_config=None, **kwargs):
                if "use_model_defaults" in kwargs:
                    raise ValueError(
                        "The following model_kwargs are not used by the model: ['use_model_defaults']"
                    )
                return inputs

        class TransformersV45Base:
            def generate(self, inputs=None, generation_config=None, use_model_defaults=None, **kwargs):
                return inputs

        class FakePeftWrapper:
            def __init__(self, base):
                self._base = base

            def get_base_model(self):
                return self._base

            def generate(self, *args, **kwargs):
                return self._base.generate(*args, **kwargs)

        self.assertFalse(npu_generator._supports_use_model_defaults(TransformersV5Base()))
        self.assertFalse(npu_generator._supports_use_model_defaults(FakePeftWrapper(TransformersV5Base())))
        self.assertTrue(npu_generator._supports_use_model_defaults(TransformersV45Base()))
        self.assertTrue(npu_generator._supports_use_model_defaults(FakePeftWrapper(TransformersV45Base())))

    def test_window_generation_error_surfaces_in_doc_trace_and_prediction_record(self):
        data = {
            "format": FORMAT,
            "dataset_id": "test-err",
            "kind": "pilot",
            "tasks": ["graph"],
            "records": [{"id": "d1", "text": "Lithium treats bipolar disorder."}],
        }

        class FailingGen:
            batch_size = 2
            receipts = {"entities": {"variant": "short_source_complete_windows"}}
            device_info = {"device": "npu"}
            sdpa_verification = {}
            weight_verification = {}

            def generate_many(self, prompts, stage, *, deadline=None, use_adapter=True):
                return [{
                    "completion_text": "",
                    "trace": {
                        "complete": False,
                        "eos_observed": False,
                        "budget_exhausted": False,
                        "deadline_exhausted": False,
                        "error": "ValueError: The following model_kwargs are not used by the model: ['use_model_defaults']",
                    },
                } for _ in prompts]

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "pred.json"
            run_dir = Path(tmp) / "pred_run"
            res = inference.run_benchmark(
                data,
                make_options(output_path=out_json, run_dir=run_dir),
                generator_factory=lambda a: FailingGen(),
                adapter_mode="lora",
            )
            self.assertEqual(res["summary"]["complete_documents"], 0)
            self.assertEqual(res["summary"]["failed_documents"], 1)
            self.assertIn("use_model_defaults", res["records"][0]["error"])


if __name__ == "__main__":
    unittest.main()
