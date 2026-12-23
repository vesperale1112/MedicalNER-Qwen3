"""CPU-only unit tests for the large-scale Schema 1115 corpus inference pipeline."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "scripts" / "corpus_inference"
INFERENCE_DIR = ROOT / "benchmarks" / "inference"
AGENT_DIR = ROOT / "agent"

for _p in (CORPUS_DIR, INFERENCE_DIR, AGENT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_rescreen_corpus as builder
import merge_corpus_outputs as merger
import npu_generator
import run_corpus_inference as runner
from schema_protocol import SchemaSemanticProtocol, load_schema


class BuildRescreenCorpusTests(unittest.TestCase):
    def test_cross_db_dedup_merges_true_duplicates_and_protects_shared_issue_dois(self):
        raw = [
            # True cross-DB duplicate: PubMed + Embase same DOI & same title (Embase has REVIEW, PubMed has KEEP)
            {
                "index": 10,
                "source": "Embase",
                "doi": "10.1000/real-study-1",
                "title": "Efficacy of Esketamine Nasal Spray in Treatment-Resistant Depression",
                "abstract": "Esketamine nasal spray improved depressive symptoms compared with placebo in adults with TRD.",
                "disease_codes": ["F32"],
                "rescreen": {"decision": "REVIEW", "phase": "abstract", "original_decision": "KEEP", "reason": "r1"},
            },
            {
                "index": 200,
                "source": "pubmed",
                "doi": "https://doi.org/10.1000/REAL-STUDY-1",
                "title": "Efficacy of Esketamine Nasal Spray in Treatment-Resistant Depression.",
                "abstract": "Esketamine nasal spray significantly improved MADRS depressive symptoms compared with placebo in adults with treatment-resistant depression.",
                "disease_codes": ["F33"],
                "rescreen": {"decision": "KEEP", "phase": "candidate", "original_decision": "KEEP", "reason": "r2"},
            },
            # Two DISTINCT conference abstracts in Embase sharing the SAME journal supplement issue DOI!
            {
                "index": 300,
                "source": "Embase",
                "doi": "10.1111/jsr.14291",
                "title": "Digital CBT for insomnia in bipolar disorder: a randomized pilot trial",
                "abstract": "We randomized 60 patients with bipolar disorder and insomnia to digital CBT versus sleep hygiene education.",
                "disease_codes": ["F31"],
                "rescreen": {"decision": "KEEP", "phase": "candidate", "original_decision": "KEEP", "reason": "r3"},
            },
            {
                "index": 301,
                "source": "Embase",
                "doi": "10.1111/jsr.14291",
                "title": "Melatonin receptor agonists for circadian rhythm sleep disorder in autism",
                "abstract": "Ramelteon reduced sleep onset latency among children diagnosed with autism spectrum disorder and delayed sleep phase.",
                "disease_codes": ["F84"],
                "rescreen": {"decision": "KEEP", "phase": "candidate", "original_decision": "KEEP", "reason": "r4"},
            },
            # Cochrane duplicate by title (no DOI on Embase copy) -> Cochrane must win priority
            {
                "index": 400,
                "source": "Embase",
                "doi": "",
                "title": "Cognitive behavioural therapy for schizophrenia: a systematic review",
                "abstract": "Short embase abstract about cognitive behavioural therapy for schizophrenia patients across trials.",
                "disease_codes": ["F20"],
                "rescreen": {"decision": "KEEP", "phase": "candidate", "original_decision": "KEEP", "reason": "r5"},
            },
            {
                "index": 5,
                "source": "cochrane",
                "doi": "10.1002/14651858.cd000001",
                "title": "Cognitive behavioural therapy for schizophrenia: a systematic review",
                "abstract": "Short embase abstract about cognitive behavioural therapy for schizophrenia patients across trials plus plain language summary.",
                "disease_codes": ["F20", "F25"],
                "rescreen": {"decision": "KEEP", "phase": "candidate", "original_decision": "KEEP", "reason": "r6"},
            },
        ]

        merged, audit = builder.deduplicate_and_merge_records(raw, refs=None)
        # Expect 4 unique records: (10+200), 300, 301, (5+400)
        self.assertEqual(len(merged), 4)
        self.assertEqual(audit["duplicates_removed"], 2)
        self.assertEqual(audit["rejected_false_collisions"]["shared_issue_doi_distinct_articles"], 1)
        self.assertEqual(audit["keep_review_cross_merges"], 1)

        by_idx = {r["index"]: r for r in merged}
        # PubMed KEEP beat Embase REVIEW and unioned disease codes
        self.assertIn(200, by_idx)
        self.assertEqual(by_idx[200]["rescreen_decision"], "KEEP")
        self.assertEqual(by_idx[200]["disease_codes"], ["F32", "F33"])
        self.assertEqual(by_idx[200]["merged_indices"], [10, 200])
        self.assertEqual(
            by_idx[200]["text"],
            f"{by_idx[200]['title']}\n\n{by_idx[200]['abstract']}",
        )
        # Both conference abstracts survived unmerged
        self.assertIn(300, by_idx)
        self.assertIn(301, by_idx)
        # Cochrane won over Embase
        self.assertIn(5, by_idx)
        self.assertEqual(by_idx[5]["merged_indices"], [5, 400])

    def test_streaming_json_write_and_iter_corpus_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "corpus.json"
            recs = [
                {"id": "1", "index": 1, "source": "pubmed", "title": "Title A", "abstract": "Abstract A", "text": "Title A\n\nAbstract A"},
                {"id": "2", "index": 2, "source": "Embase", "title": "Title B", "abstract": "Abstract B", "text": "Title B\n\nAbstract B"},
                {"id": "3", "index": 3, "source": "cochrane", "title": "Title C", "abstract": "Abstract C", "text": "Title C\n\nAbstract C"},
            ]
            builder.write_corpus_json_streaming(out, {"format": "medicalner-corpus-v1", "summary": {"n": 3}}, recs)
            # Valid full JSON
            parsed = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(len(parsed["records"]), 3)
            # Streaming loader matches
            streamed = list(runner.iter_corpus_records(out))
            self.assertEqual([r["id"] for r in streamed], ["1", "2", "3"])
            # Balanced modulo sharding across 2 shards
            s0, total0 = runner.load_shard_records(out, num_shards=2, shard_id=0)
            s1, total1 = runner.load_shard_records(out, num_shards=2, shard_id=1)
            self.assertEqual(total0, 3)
            self.assertEqual(total1, 3)
            self.assertEqual([r["id"] for r in s0], ["1", "3"])
            self.assertEqual([r["id"] for r in s1], ["2"])


class Qwen4NoOffloadPlacementTests(unittest.TestCase):
    def test_qwen4_4npu_and_8npu_asymmetric_max_memory(self):
        info_4 = {
            "device_count": 4,
            "devices": [{"index": i, "free_memory_gb": 60.6, "total_memory_gb": 60.96} for i in range(4)],
        }
        mm4 = npu_generator._build_qwen4_no_offload_max_memory("npu", info_4)
        self.assertEqual(mm4[0], "45GiB")
        self.assertEqual(mm4[1], "23GiB")
        self.assertEqual(mm4[2], "23GiB")
        self.assertEqual(mm4[3], "50GiB")
        self.assertEqual(mm4["cpu"], "160GiB")

        info_8 = {
            "device_count": 8,
            "devices": [{"index": i, "free_memory_gb": 60.6, "total_memory_gb": 60.96} for i in range(8)],
        }
        mm8 = npu_generator._build_qwen4_no_offload_max_memory("npu", info_8)
        self.assertEqual(mm8[0], "45GiB")
        self.assertEqual(mm8[1], "12GiB")
        self.assertEqual(mm8[7], "50GiB")


class FakeBatchedGenerator:
    """Deterministic fake generator that records cross-doc batch sizes per stage."""

    def __init__(self, responses_by_substr: dict[str, str]):
        self.responses_by_substr = responses_by_substr
        self.calls: list[tuple[str, int]] = []
        self.device_info = {"device": "npu", "device_count": 1}

    def generate_many(self, prompts: list[str], stage: str, *, deadline=None, use_adapter: bool = True):
        del deadline, use_adapter
        self.calls.append((stage, len(prompts)))
        results = []
        for prompt in prompts:
            comp = ""
            for key, val in self.responses_by_substr.items():
                if key in prompt:
                    comp = val
                    break
            results.append({
                "completion_text": comp,
                "trace": {
                    "complete": True,
                    "eos_observed": True,
                    "budget_exhausted": False,
                    "deadline_exhausted": False,
                    "prompt_tokens": len(prompt.split()),
                    "generated_tokens": max(1, len(comp.split())),
                },
            })
        return results


class CorpusInferenceEngineTests(unittest.TestCase):
    def test_cross_doc_batching_single_entity_shortcut_resume_and_merge(self):
        schema_spec = load_schema("schema1115")
        proto = SchemaSemanticProtocol(schema_spec, prompt_style="schema1115")

        doc1_text = "Trial One\n\nFluoxetine reduces depressive symptoms in major depressive disorder."
        doc2_text = "Trial Two\n\nOnly schizophrenia is mentioned here with no other entity."
        doc3_text = "Trial Three\n\nLithium treats bipolar disorder and may cause tremor."

        fake_gen = FakeBatchedGenerator({
            "Fluoxetine reduces": (
                "Medication\tFluoxetine\tFluoxetine\n"
                "Disease\tmajor depressive disorder\tmajor depressive disorder\n"
                "Symptom\tdepressive symptoms\tdepressive symptoms\n"
            ),
            "Only schizophrenia": "Disease\tschizophrenia\tschizophrenia\n",
            "Lithium treats": (
                "Medication\tLithium\tLithium\n"
                "Disease\tbipolar disorder\tbipolar disorder\n"
            ),
        })

        # Separate stage-aware fake generator so Stage 2 emits valid relations
        class StageAwareFake(FakeBatchedGenerator):
            def generate_many(self, prompts, stage, *, deadline=None, use_adapter=True):
                self.calls.append((stage, len(prompts)))
                outs = []
                for p in prompts:
                    if stage == "entities":
                        if "Fluoxetine reduces" in p:
                            comp = (
                                "Medication\tFluoxetine\tFluoxetine\n"
                                "Disease\tmajor depressive disorder\tmajor depressive disorder\n"
                            )
                        elif "Only schizophrenia" in p:
                            comp = "Disease\tschizophrenia\tschizophrenia\n"
                        else:
                            comp = (
                                "Medication\tLithium\tLithium\n"
                                "Disease\tbipolar disorder\tbipolar disorder\n"
                            )
                    else:
                        if "Fluoxetine reduces" in p:
                            comp = (
                                "Medication\tFluoxetine\ttherapeutically_indicated_for\t"
                                "Disease\tmajor depressive disorder\tFluoxetine reduces depressive symptoms in major depressive disorder.\n"
                            )
                        else:
                            comp = (
                                "Medication\tLithium\ttherapeutically_indicated_for\t"
                                "Disease\tbipolar disorder\tLithium treats bipolar disorder\n"
                            )
                    outs.append({
                        "completion_text": comp,
                        "trace": {
                            "complete": True,
                            "eos_observed": True,
                            "budget_exhausted": False,
                            "deadline_exhausted": False,
                            "prompt_tokens": 100,
                            "generated_tokens": 25,
                        },
                    })
                return outs

        gen = StageAwareFake({})
        docs = [
            {"id": "101", "index": 101, "source": "pubmed", "text": doc1_text, "rescreen_decision": "KEEP"},
            {"id": "102", "index": 102, "source": "Embase", "text": doc2_text, "rescreen_decision": "REVIEW"},
            {"id": "103", "index": 103, "source": "pubmed", "text": doc3_text, "rescreen_decision": "KEEP"},
        ]

        out = runner.process_macro_chunk(docs, gen, proto)
        # All 3 docs batched in ONE Stage 1 call; only 2 eligible docs in ONE Stage 2 call (doc2 skipped by single-entity shortcut!)
        self.assertEqual(gen.calls, [("entities", 3), ("relations", 2)])
        self.assertEqual([r["status"] for r in out], ["complete", "complete", "complete"])
        self.assertEqual(len(out[0]["graph"]["entities"]), 2)
        self.assertEqual(len(out[0]["graph"]["relations"]), 1)
        self.assertEqual(len(out[1]["graph"]["entities"]), 1)
        self.assertEqual(len(out[1]["graph"]["relations"]), 0)
        self.assertEqual(out[1]["stats"]["relation_windows"], 0)
        self.assertEqual(len(out[2]["graph"]["relations"]), 1)

        # End-to-end shard run + truncated tail crash recovery + resume + merge
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corpus_path = tmp_path / "in.json"
            builder.write_corpus_json_streaming(corpus_path, {"format": "medicalner-corpus-v1"}, docs)
            out_dir = tmp_path / "run_out"

            parser = runner.build_arg_parser()
            args0 = parser.parse_args([
                "--profile", "qwen3-8b-v2-ep2",
                "--input", str(corpus_path),
                "--output-dir", str(out_dir),
                "--num-shards", "2",
                "--shard-id", "0",
                "--chunk-docs", "2",
            ])
            runner.apply_corpus_profile_defaults(args0)
            gen0 = StageAwareFake({})
            prog0 = runner.run_corpus_shard(args0, generator_factory=lambda a: gen0)
            self.assertEqual(prog0["overall_processed"], 2)  # docs 101 & 103 (seq_pos 0, 2)

            # Corrupt trailing bytes to simulate mid-write crash, then verify --resume repairs and skips completed
            s0_file = out_dir / "shards" / "shard_0000_of_0002.jsonl"
            with s0_file.open("ab") as fh:
                fh.write(b'{"id":"999","truncated":')

            args0_resume = parser.parse_args([
                "--profile", "qwen3-8b-v2-ep2",
                "--input", str(corpus_path),
                "--output-dir", str(out_dir),
                "--num-shards", "2",
                "--shard-id", "0",
                "--resume",
            ])
            runner.apply_corpus_profile_defaults(args0_resume)
            called = []
            prog0_r = runner.run_corpus_shard(args0_resume, generator_factory=lambda a: called.append(a))
            self.assertEqual(called, [])
            self.assertEqual(prog0_r["resume_stats"]["truncated_tail_repaired"], 1)

            # Run shard 1
            args1 = parser.parse_args([
                "--profile", "qwen3-8b-v2-ep2",
                "--input", str(corpus_path),
                "--output-dir", str(out_dir),
                "--num-shards", "2",
                "--shard-id", "1",
            ])
            runner.apply_corpus_profile_defaults(args1)
            runner.run_corpus_shard(args1, generator_factory=lambda a: StageAwareFake({}))

            # Merge both shards
            summary = merger.merge_shards(out_dir)
            self.assertEqual(summary["unique_documents"], 3)
            self.assertEqual(summary["status_counts"], {"complete": 3})
            self.assertEqual(summary["total_entity_instances"], 5)
            self.assertEqual(summary["total_relation_instances"], 2)

            # Stage-separated mode: entities_only -> relations_only (for merged vLLM checkpoints)
            sep_dir = tmp_path / "sep_out"
            args_s1 = parser.parse_args([
                "--profile", "qwen4-35b",
                "--stage-mode", "entities_only",
                "--input", str(corpus_path),
                "--output-dir", str(sep_dir),
            ])
            runner.apply_corpus_profile_defaults(args_s1)
            self.assertFalse(args_s1.ple_cpu_offload)
            gen_s1 = StageAwareFake({})
            prog_s1 = runner.run_corpus_shard(args_s1, generator_factory=lambda a: gen_s1)
            self.assertEqual(prog_s1["overall_processed"], 3)
            self.assertEqual(gen_s1.calls, [("entities", 3)])

            args_s2 = parser.parse_args([
                "--profile", "qwen4-35b",
                "--stage-mode", "relations_only",
                "--input", str(corpus_path),
                "--output-dir", str(sep_dir),
            ])
            runner.apply_corpus_profile_defaults(args_s2)
            gen_s2 = StageAwareFake({})
            prog_s2 = runner.run_corpus_shard(args_s2, generator_factory=lambda a: gen_s2)
            self.assertEqual(prog_s2["overall_processed"], 3)
            self.assertEqual(gen_s2.calls, [("relations", 2)])
            sep_summary = merger.merge_shards(sep_dir)
            self.assertEqual(sep_summary["unique_documents"], 3)
            self.assertEqual(sep_summary["total_relation_instances"], 2)

    def test_submit_corpus_npu_dry_run_resources_and_images(self):
        submit_sh = CORPUS_DIR / "submit_corpus_npu.sh"

        # 1. Qwen3-8B HF 4x1-card independent jobs -> v3.0, 4 commands, 1:20:120
        r_q3_hf = subprocess.run(
            ["bash", str(submit_sh), "--profile", "qwen3-8b-v2-ep2", "--num-shards", "4", "--submit-all-shards", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(r_q3_hf.stdout.count(" vc submit -p "), 4)
        self.assertIn(":v3.0", r_q3_hf.stdout)
        self.assertIn("NPU=1, CPU=20, MEM=120G", r_q3_hf.stdout)
        self.assertIn("SHARD       : 3/4", r_q3_hf.stdout)
        self.assertIn("JOB=1:1", r_q3_hf.stdout)
        self.assertIn(".JOB.log", r_q3_hf.stdout)

        # 2. Qwen3-8B vLLM -> automatically uses v4.1
        r_q3_vllm = subprocess.run(
            ["bash", str(submit_sh), "--profile", "qwen3-8b-v2-ep2", "--backend", "vllm", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertIn(":v4.1", r_q3_vllm.stdout)
        self.assertIn("NPU=1, CPU=20, MEM=120G", r_q3_vllm.stdout)

        # 3. Qwen4-35B 4-card -> v4.1, 4:80:480, PLE_OFFLOAD=0
        r_q4 = subprocess.run(
            ["bash", str(submit_sh), "--profile", "qwen4-35b", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertIn(":v4.1", r_q4.stdout)
        self.assertIn("NPU=4, CPU=80, MEM=480G", r_q4.stdout)
        self.assertIn("PLE_OFFLOAD : 0", r_q4.stdout)
        self.assertIn("SCHEMA      : schema1115 / prompt_style=schema1115", r_q4.stdout)

        # 4. vLLM probe for Qwen3-8B -> uses v4.1 on 1 card
        r_probe = subprocess.run(
            ["bash", str(submit_sh), "--probe-vllm", "--profile", "qwen3-8b-v2-ep2", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertIn(":v4.1", r_probe.stdout)
        self.assertIn("action=probe_vllm", r_probe.stdout)
        self.assertIn("NPU=1, CPU=20, MEM=120G", r_probe.stdout)

        # 5. Single 8-NPU job with 8-way in-container DP for Qwen3-8B vLLM ACLGraph -> 1 job, 8:160:960G, tp=1, eager=0
        r_dp8 = subprocess.run(
            ["bash", str(submit_sh), "--profile", "qwen3-8b-v2-ep2", "--backend", "vllm", "--dp-workers", "8", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(r_dp8.stdout.count(" vc submit -p "), 1)
        self.assertIn(":v4.1", r_dp8.stdout)
        self.assertIn("NPU=8, CPU=160, MEM=960G", r_dp8.stdout)
        self.assertIn("DP_WORKERS  : 8 in-container workers (tp_per_worker=1, shards=0..7/8, eager=0)", r_dp8.stdout)
        self.assertIn("DP_WORKERS=\\'8\\'", r_dp8.stdout)
        self.assertIn("NUM_SHARDS=\\'8\\'", r_dp8.stdout)
        self.assertIn("VLLM_TP=\\'1\\'", r_dp8.stdout)
        self.assertIn("VLLM_ENFORCE_EAGER=\\'0\\'", r_dp8.stdout)

        # 6. Qwen4-35B vLLM 4-card serial -> v4.2, 4:80:480G, isolated output dir (never overwrites qwen3-8b)
        r_q4_vllm = subprocess.run(
            [
                "bash", str(submit_sh),
                "--profile", "qwen4-35b",
                "--backend", "vllm",
                "--vllm-enable-expert-parallel",
                "--vllm-engram-cpu-offload",
                "--vllm-compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
                "--dry-run",
            ],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(r_q4_vllm.stdout.count(" vc submit -p "), 1)
        self.assertIn(":v4.2", r_q4_vllm.stdout)
        self.assertIn("NPU=4, CPU=80, MEM=480G", r_q4_vllm.stdout)
        self.assertIn("SHARD       : 0/1", r_q4_vllm.stdout)
        self.assertIn("OUTPUT_DIR  : outputs/corpus_kg_extraction/qwen4_35b_schema1115_vllm", r_q4_vllm.stdout)
        self.assertNotIn("qwen3_8b", r_q4_vllm.stdout)
        self.assertIn("VLLM_ENABLE_EXPERT_PARALLEL=\\'1\\'", r_q4_vllm.stdout)
        self.assertIn("VLLM_ENGRAM_CPU_OFFLOAD=\\'1\\'", r_q4_vllm.stdout)
        self.assertIn("FULL_DECODE_ONLY", r_q4_vllm.stdout)

        # 7. Qwen4-35B vLLM probe -> automatically uses v4.2 on 4 cards
        r_q4_probe = subprocess.run(
            ["bash", str(submit_sh), "--probe-vllm", "--profile", "qwen4-35b", "--dry-run"],
            check=True, capture_output=True, text=True,
        )
        self.assertIn(":v4.2", r_q4_probe.stdout)
        self.assertIn("NPU=4, CPU=80, MEM=480G", r_q4_probe.stdout)
        self.assertIn("action=probe_vllm", r_q4_probe.stdout)

    def test_dockerfile_qwen4_v4_1_custom_opp_and_run_script_vllm_cache(self):
        import ast
        import re

        dockerfile = (ROOT / "docker" / "Dockerfile.qwen4").read_text(encoding="utf-8")
        # Separate ENV for VLLM_ASCEND_CUSTOM_OPP before referencing it (legacy docker builder requirement)
        opp_line = (
            "ENV VLLM_ASCEND_CUSTOM_OPP=/vllm-ascend/csrc/build/_CPack_Packages/Linux/External/"
            "cann-ops-transformer-custom_linux-aarch64.run/packages/vendors/custom_transformer"
        )
        self.assertIn(opp_line, dockerfile)
        opp_pos = dockerfile.index(opp_line)
        env2_pos = dockerfile.index(
            "ENV ASCEND_CUSTOM_OPP_PATH=${VLLM_ASCEND_CUSTOM_OPP}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}",
        )
        workdir_pos = dockerfile.index("WORKDIR /workspace")
        self.assertLess(opp_pos, env2_pos)
        self.assertLess(env2_pos, workdir_pos)
        self.assertIn(
            "LD_LIBRARY_PATH=${VLLM_ASCEND_CUSTOM_OPP}/op_api/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}",
            dockerfile,
        )
        self.assertIn("VLLM_WORKER_MULTIPROC_METHOD=spawn", dockerfile)
        self.assertIn("aclnnAddRmsNormBias", dockerfile)
        self.assertNotIn("<<EOF", dockerfile)
        self.assertNotIn("<<'EOF'", dockerfile)

        # Extract the custom-opp static check python3 -c snippet and verify it parses & executes cleanly
        match = re.search(
            r'RUN python3 -c "(import os, pathlib;.*aclnnAddRmsNormBias[^"]*)"',
            dockerfile,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(match, "Expected custom-opp static check RUN block in Dockerfile.qwen4")
        joined_py = re.sub(r"\\\n\s*", " ", match.group(1))
        ast.parse(joined_py)

        # Verify run_corpus_npu.sh isolates VLLM_CACHE_ROOT in local /tmp and keeps custom OPP fallback
        run_sh = (CORPUS_DIR / "run_corpus_npu.sh").read_text(encoding="utf-8")
        self.assertIn('export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${TMPDIR}/corpus_vllm_${JOB_SCOPE}}"', run_sh)
        self.assertIn("libcust_opapi.so", run_sh)
        self.assertIn("ASCEND_CUSTOM_OPP_PATH", run_sh)
        self.assertIn("/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer", run_sh)
        self.assertIn("VLLM_ENABLE_EXPERT_PARALLEL", run_sh)
        self.assertIn("VLLM_ENGRAM_CPU_OFFLOAD", run_sh)

    def test_dockerfile_qwen4_vllm_v4_2_and_build_script(self):
        import ast
        import re

        df_path = ROOT / "docker" / "Dockerfile.qwen4-vllm"
        dockerfile = df_path.read_text(encoding="utf-8")
        self.assertIn("ARG BASE_IMAGE=quay.m.daocloud.io/ascend/vllm-ascend:qwen4-35b-a3b", dockerfile)
        opp_line = (
            "ENV VLLM_ASCEND_CUSTOM_OPP="
            "/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
        )
        self.assertIn(opp_line, dockerfile)
        opp_pos = dockerfile.index(opp_line)
        env2_pos = dockerfile.index(
            "ENV ASCEND_CUSTOM_OPP_PATH=${VLLM_ASCEND_CUSTOM_OPP}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}",
        )
        workdir_pos = dockerfile.index("WORKDIR /workspace")
        self.assertLess(opp_pos, env2_pos)
        self.assertLess(env2_pos, workdir_pos)
        self.assertIn(
            "LD_LIBRARY_PATH=${VLLM_ASCEND_CUSTOM_OPP}/op_api/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}",
            dockerfile,
        )
        self.assertIn("VLLM_WORKER_MULTIPROC_METHOD=spawn", dockerfile)
        self.assertIn("aclnnAddRmsNormBias", dockerfile)
        self.assertNotIn("<<EOF", dockerfile)
        self.assertNotIn("<<'EOF'", dockerfile)

        match = re.search(
            r'RUN python3 -c "(import importlib\.metadata as md, os, pathlib;.*)"',
            dockerfile,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(match, "Expected static check RUN block in Dockerfile.qwen4-vllm")
        joined_py = re.sub(r"\\\n\s*", " ", match.group(1))
        ast.parse(joined_py)

        # Verify build script defaults to v4.2 and refuses to overwrite v4.0 / v4.1
        build_sh = ROOT / "scripts" / "build_medicalner_qwen4_vllm_npu_image.sh"
        build_text = build_sh.read_text(encoding="utf-8")
        self.assertIn('IMAGE_TAG="${IMAGE_TAG:-v4.2}"', build_text)
        r_refuse = subprocess.run(
            ["bash", str(build_sh), "--image-tag", "v4.1"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(r_refuse.returncode, 0)
        self.assertIn("Refusing to overwrite", r_refuse.stderr)

    def test_vllm_semantic_generator_mocked_token_ids_and_lora_requests(self):
        import types
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "Qwen3-8B"
            base_dir.mkdir()
            (base_dir / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")

            adapters = {}
            for stage, variant in (("entities", "short_source_complete_windows"), ("relations", "short_canonical")):
                d = root / stage
                d.mkdir()
                (d / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
                (d / "adapter_model.safetensors").write_bytes(b"weights-" + stage.encode())
                files_sha = npu_generator.adapter_files_digest(d)
                (d / "training_manifest.json").write_text(json.dumps({
                    "contract": "semantic-text-v1",
                    "stage": stage,
                    "variant": variant,
                    "completed": True,
                    "smoke_only": False,
                    "adapter_files_sha256": files_sha,
                    "adapter_final_sha256": "a" * 64,
                }), encoding="utf-8")
                adapters[stage] = d

            recorded_llm_init = {}
            recorded_generate = []

            class FakeTokensPrompt(dict):
                def __init__(self, *, prompt_token_ids):
                    super().__init__(prompt_token_ids=list(prompt_token_ids))

            class FakeSamplingParams:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs

            class FakeLoRARequest:
                def __init__(self, name, int_id, path):
                    self.name = name
                    self.int_id = int_id
                    self.path = path

            class FakeCompletionOutput:
                def __init__(self, token_ids, finish_reason="stop", stop_reason=99):
                    self.token_ids = token_ids
                    self.finish_reason = finish_reason
                    self.stop_reason = stop_reason

            class FakeRequestOutput:
                def __init__(self, token_ids):
                    self.outputs = [FakeCompletionOutput(token_ids)]

            class FakeLLM:
                def __init__(self, **kwargs):
                    recorded_llm_init.update(kwargs)

                def generate(self, prompts, sampling_params, **kwargs):
                    recorded_generate.append((prompts, sampling_params.kwargs, kwargs))
                    # Return ASCII codes for "Disease\tTRD\tTRD\n" without trailing EOS (testing vLLM stop normalization!)
                    out_ids = [ord(c) for c in "Disease\tTRD\tTRD\n"]
                    return [FakeRequestOutput(out_ids) for _ in prompts]

            class FakeTokenizer:
                eos_token_id = 99
                pad_token_id = 0

                def apply_chat_template(self, messages, **kwargs):
                    assert kwargs["enable_thinking"] is False
                    return messages[0]["content"] + "</think>"

                def encode(self, text, **kwargs):
                    return [ord(c) for c in text]

                def decode(self, ids, **kwargs):
                    return "".join(chr(i) for i in ids)

            fake_vllm = types.ModuleType("vllm")
            fake_vllm.__version__ = "0.18.0-ascend"
            fake_vllm.LLM = FakeLLM
            fake_vllm.SamplingParams = FakeSamplingParams

            fake_vllm_inputs = types.ModuleType("vllm.inputs")
            fake_vllm_inputs.TokensPrompt = FakeTokensPrompt

            fake_vllm_lora = types.ModuleType("vllm.lora")
            fake_vllm_lora_req = types.ModuleType("vllm.lora.request")
            fake_vllm_lora_req.LoRARequest = FakeLoRARequest

            fake_torch = types.ModuleType("torch")
            fake_torch.npu = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
            fake_torch_npu = types.ModuleType("torch_npu")
            fake_transformers = types.ModuleType("transformers")
            fake_transformers.AutoTokenizer = types.SimpleNamespace(
                from_pretrained=lambda *a, **kw: FakeTokenizer()
            )

            with mock.patch.dict(sys.modules, {
                "transformers": fake_transformers,
                "vllm": fake_vllm,
                "vllm.inputs": fake_vllm_inputs,
                "vllm.lora": fake_vllm_lora,
                "vllm.lora.request": fake_vllm_lora_req,
            }), mock.patch.dict(os.environ, {
                "ASCEND_VISIBLE_DEVICES": "7,0,1,2,3,4,5,6",
                "ASCEND_RT_VISIBLE_DEVICES": "4",
            }, clear=False):
                os.environ.pop("VLLM_WORKER_MULTIPROC_METHOD", None)
                gen = runner.VllmSemanticGenerator(
                    base_dir,
                    adapters["entities"],
                    adapters["relations"],
                    model_profile="qwen3-8b-v2-ep2",
                    lora_mode="dynamic",
                    max_input_tokens=512,
                    max_new_tokens=128,
                    batch_size=16,
                )
                self.assertEqual(os.environ.get("VLLM_WORKER_MULTIPROC_METHOD"), "spawn")
                self.assertEqual(gen.device_info["device"], "npu")
                self.assertEqual(gen.device_info["device_count"], 1)
                self.assertTrue(recorded_llm_init["enable_lora"])
                self.assertEqual(recorded_llm_init["max_lora_rank"], 16)
                self.assertEqual(recorded_llm_init["tensor_parallel_size"], 1)

                # Also verify range & multi-card env parsing without touching torch_npu
                self.assertEqual(runner._count_visible_device_spec("0-2,4"), 4)
                self.assertEqual(runner._count_visible_device_spec("0,1,2,3"), 4)

                outs = gen.generate_many(["prompt A", "prompt B"], "entities", use_adapter=True)
                self.assertEqual(len(outs), 2)
                self.assertTrue(outs[0]["trace"]["complete"])
                self.assertTrue(outs[0]["trace"]["eos_observed"])
                self.assertEqual(outs[0]["completion_text"], "Disease\tTRD\tTRD\n")
                # Check LoRARequest passed to vLLM
                _, sp_kw, gen_kw = recorded_generate[0]
                self.assertEqual(sp_kw["temperature"], 0.0)
                self.assertEqual(sp_kw["stop_token_ids"], [99])
                self.assertEqual(gen_kw["lora_request"].int_id, 1)
                self.assertEqual(gen_kw["lora_request"].name, "medicalner_entities")
                # Default Qwen3-8B init must NOT pass Qwen4-only kwargs
                self.assertNotIn("enable_expert_parallel", recorded_llm_init)
                self.assertNotIn("engram_config", recorded_llm_init)
                self.assertNotIn("compilation_config", recorded_llm_init)

                # Verify optional Qwen4 vLLM knobs forward cleanly to LLM(**llm_kwargs)
                recorded_llm_init.clear()
                gen_q4_opts = runner.VllmSemanticGenerator(
                    base_dir,
                    adapters["entities"],
                    adapters["relations"],
                    model_profile="qwen3-8b-v2-ep2",
                    lora_mode="dynamic",
                    max_input_tokens=512,
                    max_new_tokens=128,
                    batch_size=16,
                    enable_expert_parallel=True,
                    engram_cpu_offload=True,
                    compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
                    additional_config={"enable_cpu_binding": True},
                    tokenizer_mode="auto",
                )
                self.assertTrue(recorded_llm_init["enable_expert_parallel"])
                self.assertEqual(
                    recorded_llm_init["engram_config"],
                    {"cpu_offload": True, "dp_shared_memory": False},
                )
                self.assertEqual(
                    recorded_llm_init["compilation_config"],
                    {"cudagraph_mode": "FULL_DECODE_ONLY"},
                )
                self.assertEqual(recorded_llm_init["additional_config"], {"enable_cpu_binding": True})
                self.assertEqual(recorded_llm_init["tokenizer_mode"], "auto")
                self.assertTrue(gen_q4_opts.device_info["enable_expert_parallel"])
                self.assertEqual(
                    gen_q4_opts.device_info["engram_config"],
                    {"cpu_offload": True, "dp_shared_memory": False},
                )


if __name__ == "__main__":
    unittest.main()
