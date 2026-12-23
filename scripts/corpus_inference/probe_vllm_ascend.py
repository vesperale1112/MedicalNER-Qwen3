#!/usr/bin/env python3
"""Probe vLLM / vLLM-Ascend compatibility and throughput inside the Ascend NPU image (v4.0).

Checks:
  1. Installed versions of torch, torch_npu, transformers, peft, vllm, vllm_ascend, and
     visible Ascend NPU devices/HBM.
  2. Whether the requested model profile (``qwen3-8b-v2-ep2`` on 1x 910B or ``qwen4-35b``
     on 4x 910B) loads cleanly in vLLM (base, dynamic LoRA, or merged model).
  3. Measures end-to-end batched throughput (prompts/s and output tokens/s) on real
     Schema 1115 Stage 1 prompts from KG-40 or the merged corpus.
  4. Saves a structured JSON report so we can immediately decide whether to run full
     70k-article inference with ``--backend vllm`` (dynamic LoRA or merged) vs ``--backend hf``.
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any

# Critical on Ascend NPU: force 'spawn' BEFORE importing vllm so EngineCore never forks
# an initialized CANN/torch_npu runtime context.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
INFERENCE_DIR = ROOT / "benchmarks" / "inference"
AGENT_DIR = ROOT / "agent"

for _extra in (SCRIPT_DIR, INFERENCE_DIR, AGENT_DIR):
    if _extra.is_dir() and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from model_profiles import get_profile, resolve_profile_name
from run_corpus_inference import VllmSemanticGenerator, _parse_optional_json_dict, load_shard_records
from schema_protocol import SchemaSemanticProtocol, load_schema
from semantic.data import source_windows


def _pkg_version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def collect_environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "packages": {
            pkg: _pkg_version(pkg)
            for pkg in (
                "torch",
                "torch-npu",
                "torch_npu",
                "transformers",
                "peft",
                "accelerate",
                "vllm",
                "vllm-ascend",
                "vllm_ascend",
                "safetensors",
                "tokenizers",
                "tiktoken",
            )
        },
        "npu": {},
    }
    # Query NPU HBM in an isolated short-lived subprocess so THIS parent process NEVER
    # initializes CANN/torch_npu before vLLM launches EngineCore.
    npu_probe_code = (
        "import json, torch, torch_npu\n"
        "cnt = int(torch_npu.npu.device_count())\n"
        "devs = []\n"
        "for i in range(cnt):\n"
        "    e = {'index': i}\n"
        "    try:\n"
        "        fb, tb = torch.npu.mem_get_info(i)\n"
        "        e['free_gb'] = round(fb / (1024**3), 2)\n"
        "        e['total_gb'] = round(tb / (1024**3), 2)\n"
        "    except Exception as exc:\n"
        "        e['error'] = str(exc)\n"
        "    devs.append(e)\n"
        "print(json.dumps({'available': bool(torch.npu.is_available()), 'device_count': cnt, 'devices': devs}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", npu_probe_code],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        last_json = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.strip().startswith("{")), "")
        info["npu"] = json.loads(last_json) if last_json else {"available": False, "error": "empty subprocess output"}
    except Exception as exc:
        info["npu"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    # Inspect vLLM registered architectures if vllm is installed
    try:
        from vllm.model_executor.models import ModelRegistry

        archs = sorted(ModelRegistry.get_supported_archs())
        info["vllm_qwen_archs"] = [a for a in archs if "qwen" in a.lower()]
    except Exception as exc:
        info["vllm_qwen_archs_error"] = f"{type(exc).__name__}: {exc}"

    return info


def build_sample_prompts(input_path: Path, count: int) -> list[str]:
    schema_spec = load_schema("schema1115")
    proto = SchemaSemanticProtocol(schema_spec, prompt_style="schema1115")
    docs, _ = load_shard_records(input_path, num_shards=1, shard_id=0, limit=count)
    prompts: list[str] = []
    for doc in docs:
        windows = source_windows(doc["text"], 3200, 600)
        a, b = windows[0]
        meta = {
            "source_type": "free_text",
            "variant": "short_source",
            "order": "source",
            "source_window": {"start": a, "end": b, "index": 0, "full_source_fallback": False},
            "relation_entity_table_scope": None,
        }
        prompts.append(proto.build_entity_prompt(doc["text"][a:b], meta, "source"))
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="qwen3-8b-v2-ep2")
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--entity-adapter", default=None)
    parser.add_argument("--relation-adapter", default=None)
    parser.add_argument("--lora-mode", choices=("dynamic", "merged", "base"), default="dynamic")
    parser.add_argument("--tp", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--enable-expert-parallel", action="store_true")
    parser.add_argument("--engram-cpu-offload", action="store_true")
    parser.add_argument("--engram-config", default=None)
    parser.add_argument("--compilation-config", default=None)
    parser.add_argument("--additional-config", default=None)
    parser.add_argument("--tokenizer-mode", default=None)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "benchmarks" / "datasets" / "kg_40" / "dhy_pilot.json",
    )
    parser.add_argument("--num-prompts", type=int, default=16)
    parser.add_argument("--output-report", type=Path, default=None)
    args = parser.parse_args()

    profile = get_profile(resolve_profile_name(args.profile))
    base_model = args.base_model or profile.base_model
    entity_adapter = args.entity_adapter or profile.entity_adapter
    relation_adapter = args.relation_adapter or profile.relation_adapter

    print("===== [1/3] Environment & vLLM-Ascend Registry Check =====", flush=True)
    env_info = collect_environment_info()
    print(json.dumps(env_info, ensure_ascii=False, indent=2), flush=True)

    report: dict[str, Any] = {
        "profile": profile.name,
        "base_model": base_model,
        "lora_mode": args.lora_mode,
        "environment": env_info,
        "probe_passed": False,
    }

    if not env_info["packages"].get("vllm"):
        report["error"] = "vllm package is not installed in this container image"
        print(f"[FAIL] {report['error']}", file=sys.stderr, flush=True)
    else:
        print(
            f"===== [2/3] Loading {profile.name} via vLLM (lora_mode={args.lora_mode}, tp={args.tp or 'auto'}) =====",
            flush=True,
        )
        prompts = build_sample_prompts(args.input, args.num_prompts)
        t_init = time.monotonic()
        try:
            gen = VllmSemanticGenerator(
                base_model,
                entity_adapter if args.lora_mode == "dynamic" else None,
                relation_adapter if args.lora_mode == "dynamic" else None,
                model_profile=profile.name,
                lora_mode=args.lora_mode,
                max_input_tokens=6144,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.max_num_seqs,
                tensor_parallel_size=args.tp,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                max_num_seqs=args.max_num_seqs,
                enforce_eager=args.enforce_eager,
                enable_expert_parallel=args.enable_expert_parallel,
                engram_cpu_offload=args.engram_cpu_offload,
                engram_config=_parse_optional_json_dict(args.engram_config, "--engram-config"),
                compilation_config=_parse_optional_json_dict(args.compilation_config, "--compilation-config"),
                additional_config=_parse_optional_json_dict(args.additional_config, "--additional-config"),
                tokenizer_mode=args.tokenizer_mode,
                stage_mode="entities_only" if args.lora_mode != "dynamic" else "interleaved",
            )
            init_sec = time.monotonic() - t_init
            report["init_seconds"] = round(init_sec, 2)
            report["device_info"] = gen.device_info

            print(f"===== [3/3] Benchmarking {len(prompts)} Stage-1 Entity Prompts =====", flush=True)
            # Warmup 2 prompts
            _ = gen.generate_many(prompts[: min(2, len(prompts))], "entities", use_adapter=(args.lora_mode != "base"))
            t_bench = time.monotonic()
            outputs = gen.generate_many(prompts, "entities", use_adapter=(args.lora_mode != "base"))
            bench_sec = max(1e-6, time.monotonic() - t_bench)

            complete_cnt = sum(bool((o.get("trace") or {}).get("complete")) for o in outputs)
            prompt_toks = sum(int((o.get("trace") or {}).get("prompt_tokens", 0)) for o in outputs)
            gen_toks = sum(int((o.get("trace") or {}).get("generated_tokens", 0)) for o in outputs)

            rel_switch_ok: bool | None = None
            if args.lora_mode == "dynamic" and prompts:
                print("===== [3b/3] Verifying Stage-2 Relations LoRA Adapter Switch (2 prompts) =====", flush=True)
                rel_outs = gen.generate_many(prompts[: min(2, len(prompts))], "relations", use_adapter=True)
                rel_switch_ok = len(rel_outs) > 0 and all(
                    int((o.get("trace") or {}).get("generated_tokens", 0)) > 0 for o in rel_outs
                )

            # Rough full-corpus projection (assuming Stage 1 + Stage 2 ~= 2.5x Stage 1 time)
            est_sec_per_doc_both_stages = (bench_sec / max(1, len(prompts))) * 2.5
            est_71k_hours_1_worker = (71000 * est_sec_per_doc_both_stages) / 3600.0

            report.update({
                "probe_passed": complete_cnt > 0 and (rel_switch_ok is not False),
                "num_prompts": len(prompts),
                "complete_prompts": complete_cnt,
                "relation_adapter_switch_ok": rel_switch_ok,
                "bench_seconds": round(bench_sec, 2),
                "prompt_tokens": prompt_toks,
                "generated_tokens": gen_toks,
                "prompts_per_second": round(len(prompts) / bench_sec, 3),
                "gen_tokens_per_second": round(gen_toks / bench_sec, 1),
                "est_71k_docs_hours_this_worker": round(est_71k_hours_1_worker, 1),
                "sample_completion_preview": (outputs[0].get("completion_text") or "")[:400] if outputs else "",
            })
            print(json.dumps({k: v for k, v in report.items() if k != "environment"}, ensure_ascii=False, indent=2), flush=True)
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            report["traceback"] = traceback.format_exc()
            print(f"[FAIL] vLLM probe raised: {report['error']}", file=sys.stderr, flush=True)
            print(report["traceback"], file=sys.stderr, flush=True)

    if args.output_report is not None:
        args.output_report.parent.mkdir(parents=True, exist_ok=True)
        args.output_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved probe report to {args.output_report}", flush=True)

    if not report["probe_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
