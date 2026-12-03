#!/usr/bin/env python3
"""Fast server-side preflight check for Qwen3.8-27B on 4× Ascend 910B before training.

Verifies (without loading the 54 GB model weights):
1. Python, PyTorch, torch_npu, transformers, peft, accelerate, deepspeed, safetensors,
   Qwen3_5ForCausalLM importability, and NPU device count / HBM memory.
2. Base model directory, config metadata (model_type, architectures, layers, vocab,
   max_position_embeddings, hybrid layer_types), and Qwen3 non-thinking chat template.
3. DATA_DIR/STAGE_RELEASE.json, LF-normalized ontology.json SHA256, and SHA256 of all
   four JSONL files (train/smoke × entities/relations).
4. Exact Qwen3.8-27B tokenizer length & EOS audit across ALL entity & relation rows
   using batched Rust fast tokenization, writing ``preflight_report.json``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import sys
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = SCRIPT_DIR.parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
AGENT_DIR = REPO_ROOT / "agent"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from generative.chat import render_prompt
from train_qwen38_npu import (
    DEFAULT_BASE_MODEL,
    DEFAULT_DATA_DIR,
    _safe_base_input_digest,
    normalized_lf_sha256,
    sha256_file,
    write_json,
)


def _quantiles(values: list[int]) -> dict[str, int]:
    if not values:
        return {}
    ordered = sorted(values)
    n = len(ordered)
    return {
        "min": ordered[0],
        "p50": ordered[int((n - 1) * 0.50)],
        "p90": ordered[int((n - 1) * 0.90)],
        "p95": ordered[int((n - 1) * 0.95)],
        "p99": ordered[int((n - 1) * 0.99)],
        "max": ordered[-1],
    }


def _check_environment() -> dict[str, Any]:
    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "packages": {},
        "qwen3_5_import_ok": False,
        "npu": {"available": False, "device_count": 0, "devices": []},
        "cuda": {"available": False, "device_count": 0},
    }
    for pkg in ("torch", "transformers", "peft", "accelerate", "deepspeed", "safetensors", "tokenizers"):
        try:
            report["packages"][pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][pkg] = None

    npu_ver = None
    for name in ("torch-npu", "torch_npu"):
        try:
            npu_ver = importlib.metadata.version(name)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    report["packages"]["torch_npu"] = npu_ver

    try:
        from transformers import AutoModelForCausalLM, Qwen3_5ForCausalLM  # noqa: F401

        report["qwen3_5_import_ok"] = True
    except Exception as exc:
        report["qwen3_5_import_error"] = f"{type(exc).__name__}: {exc}"

    try:
        import torch

        try:
            import torch_npu  # noqa: F401
        except Exception as exc:
            report["npu"]["import_error"] = f"{type(exc).__name__}: {exc}"

        if hasattr(torch, "npu") and torch.npu.is_available():
            count = int(torch.npu.device_count())
            devices = []
            for idx in range(count):
                dev_info: dict[str, Any] = {"index": idx}
                try:
                    props = torch.npu.get_device_properties(idx)
                    dev_info["name"] = getattr(props, "name", str(props))
                    total_mem = getattr(props, "total_memory", None)
                    if total_mem is not None:
                        dev_info["total_memory_gb"] = round(total_mem / (1024**3), 2)
                except Exception:
                    pass
                try:
                    free_b, total_b = torch.npu.mem_get_info(idx)
                    dev_info["free_memory_gb"] = round(free_b / (1024**3), 2)
                    dev_info["total_memory_gb"] = round(total_b / (1024**3), 2)
                except Exception:
                    pass
                devices.append(dev_info)
            report["npu"] = {"available": True, "device_count": count, "devices": devices}

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            report["cuda"] = {
                "available": True,
                "device_count": int(torch.cuda.device_count()),
            }
    except Exception as exc:
        report["torch_import_error"] = f"{type(exc).__name__}: {exc}"

    return report


def _check_model_and_tokenizer(base_model: Path) -> tuple[dict[str, Any], Any]:
    from transformers import AutoConfig, AutoTokenizer

    if not base_model.is_dir() or not (base_model / "config.json").is_file():
        raise FileNotFoundError(f"Base model directory missing config.json: {base_model}")

    cfg = AutoConfig.from_pretrained(str(base_model), local_files_only=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    layer_types = getattr(text_cfg, "layer_types", None)
    layer_type_counts = dict(Counter(layer_types)) if isinstance(layer_types, (list, tuple)) else None

    tokenizer = AutoTokenizer.from_pretrained(str(base_model), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    template_check: dict[str, Any] = {"ok": False}
    try:
        rendered = render_prompt(tokenizer, "Extract medical entities from this test sentence.")
        template_check = {
            "ok": True,
            "ends_with_close_think": rendered.rstrip().endswith("</think>"),
            "rendered_tail": rendered[-120:],
        }
    except Exception as exc:
        raw_rendered = None
        try:
            raw_rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": "Extract medical entities from this test sentence."}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except Exception as inner_exc:
            raw_rendered = f"<apply_chat_template failed: {type(inner_exc).__name__}: {inner_exc}>"
        template_check = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "raw_rendered_tail": str(raw_rendered)[-200:],
        }

    safetensors_files = sorted(p.name for p in base_model.glob("*.safetensors"))
    total_weight_gb = round(
        sum((base_model / name).stat().st_size for name in safetensors_files) / (1024**3), 2
    )

    info = {
        "base_model": str(base_model),
        "base_input_sha256": _safe_base_input_digest(base_model),
        "model_type": getattr(cfg, "model_type", None),
        "text_model_type": getattr(text_cfg, "model_type", None),
        "architectures": list(getattr(cfg, "architectures", None) or []),
        "num_hidden_layers": getattr(text_cfg, "num_hidden_layers", None),
        "hidden_size": getattr(text_cfg, "hidden_size", None),
        "vocab_size": getattr(text_cfg, "vocab_size", None),
        "max_position_embeddings": getattr(text_cfg, "max_position_embeddings", None),
        "layer_type_counts": layer_type_counts,
        "safetensors_shards": len(safetensors_files),
        "safetensors_total_gb": total_weight_gb,
        "eos_token": getattr(tokenizer, "eos_token", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "chat_template_check": template_check,
    }
    return info, tokenizer


def _audit_jsonl_tokens(
    jsonl_path: Path,
    tokenizer: Any,
    *,
    stage: str,
    max_length: int,
    batch_size: int = 512,
    use_render_prompt: bool = True,
) -> dict[str, Any]:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if type(eos_id) is not int or eos_id < 0:
        raise ValueError(f"Tokenizer has invalid eos_token_id: {eos_id!r}")

    t0 = time.time()
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    total_lens: list[int] = []
    prompt_lens: list[int] = []
    completion_lens: list[int] = []
    over_budget: list[dict[str, Any]] = []
    eos_in_completion: list[str] = []
    empty_violations: list[str] = []

    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        rendered_prompts = []
        completions = []
        for row in chunk:
            if use_render_prompt:
                rendered_prompts.append(render_prompt(tokenizer, row["prompt"]))
            else:
                rendered_prompts.append(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": row["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            completions.append(row["completion"] or "")

        p_enc = tokenizer(rendered_prompts, add_special_tokens=False, truncation=False)["input_ids"]
        c_enc = tokenizer(completions, add_special_tokens=False, truncation=False)["input_ids"]

        for row, p_ids, c_ids in zip(chunk, p_enc, c_enc):
            allow_empty = stage == "relations" and bool(
                (row.get("metadata") or {}).get("allow_empty_supervision")
            )
            if eos_id in c_ids:
                eos_in_completion.append(str(row.get("id")))
            if not c_ids and not allow_empty:
                empty_violations.append(str(row.get("id")))
            c_len = len(c_ids) + 1  # +1 for appended EOS
            p_len = len(p_ids)
            t_len = p_len + c_len
            prompt_lens.append(p_len)
            completion_lens.append(c_len)
            total_lens.append(t_len)
            if t_len > max_length:
                over_budget.append(
                    {
                        "id": row.get("id"),
                        "total_tokens": t_len,
                        "prompt_tokens": p_len,
                        "completion_tokens": c_len,
                    }
                )

    return {
        "file": str(jsonl_path),
        "stage": stage,
        "rows": len(rows),
        "max_length_budget": max_length,
        "passed": (len(over_budget) == 0 and len(eos_in_completion) == 0 and len(empty_violations) == 0),
        "total_tokens_one_pass": sum(total_lens),
        "total_length_quantiles": _quantiles(total_lens),
        "prompt_length_quantiles": _quantiles(prompt_lens),
        "completion_length_quantiles": _quantiles(completion_lens),
        "over_budget_count": len(over_budget),
        "over_budget_examples": over_budget[:20],
        "eos_in_completion_count": len(eos_in_completion),
        "eos_in_completion_examples": eos_in_completion[:20],
        "empty_completion_violation_count": len(empty_violations),
        "empty_completion_violation_examples": empty_violations[:20],
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--require-npu-count", type=int, default=0)
    parser.add_argument(
        "--report-json",
        default="outputs/qwen38_27b_schema1115_two_stage/preflight_report.json",
    )
    parser.add_argument("--skip-token-audit", action="store_true")
    args = parser.parse_args(argv)

    started = time.time()
    errors: list[str] = []

    print("=== 1. ENVIRONMENT & NPU CHECK ===", flush=True)
    env_report = _check_environment()
    print(json.dumps(env_report, ensure_ascii=False, indent=2), flush=True)
    if not env_report.get("qwen3_5_import_ok"):
        errors.append(
            f"Qwen3_5ForCausalLM import failed: {env_report.get('qwen3_5_import_error')}"
        )
    if args.require_npu_count > 0:
        actual_npus = int(env_report["npu"].get("device_count", 0))
        if actual_npus < args.require_npu_count:
            errors.append(
                f"Expected >= {args.require_npu_count} Ascend NPUs, found {actual_npus}"
            )

    print("\n=== 2. BASE MODEL & CHAT TEMPLATE CHECK ===", flush=True)
    base_model_path = Path(args.base_model)
    model_report: dict[str, Any] = {}
    tokenizer = None
    try:
        model_report, tokenizer = _check_model_and_tokenizer(base_model_path)
        print(json.dumps(model_report, ensure_ascii=False, indent=2), flush=True)
        if not model_report["chat_template_check"].get("ok"):
            errors.append(
                "Chat template check failed (render_prompt did not produce expected </think> suffix): "
                + str(model_report["chat_template_check"])
            )
    except Exception as exc:
        model_report = {"error": f"{type(exc).__name__}: {exc}", "base_model": str(base_model_path)}
        errors.append(f"Base model/tokenizer load failed: {exc}")
        print(json.dumps(model_report, ensure_ascii=False, indent=2), flush=True)

    print("\n=== 3. STAGE_RELEASE.json, ONTOLOGY & SHA256 CHECK ===", flush=True)
    data_dir = Path(args.data_dir)
    release_path = data_dir / "STAGE_RELEASE.json"
    data_report: dict[str, Any] = {"data_dir": str(data_dir), "files": {}}
    release_manifest = None
    if not release_path.is_file():
        errors.append(f"Missing STAGE_RELEASE.json at {release_path}")
    else:
        release_manifest = json.loads(release_path.read_text(encoding="utf-8"))
        ontology_path = AGENT_DIR / "kg_agent" / "ontology.json"
        local_ont_sha = normalized_lf_sha256(ontology_path)
        release_ont_sha = release_manifest.get("ontology_sha256")
        ont_ok = local_ont_sha == release_ont_sha
        data_report["ontology_sha256_local_lf"] = local_ont_sha
        data_report["ontology_sha256_release"] = release_ont_sha
        data_report["ontology_sha256_match"] = ont_ok
        data_report["cutoff_len"] = release_manifest.get("cutoff_len")
        if not ont_ok:
            errors.append(
                f"LF-normalized ontology.json SHA256 mismatch: local={local_ont_sha} vs release={release_ont_sha}"
            )
        for stage in ("entities", "relations"):
            item = release_manifest["stages"][stage]
            for file_key, sha_key in (("file", "sha256"), ("smoke_file", "smoke_sha256")):
                fpath = data_dir / item[file_key]
                expected_sha = item[sha_key]
                if not fpath.is_file():
                    data_report["files"][item[file_key]] = {"exists": False, "expected_sha256": expected_sha}
                    errors.append(f"Missing data file: {fpath}")
                else:
                    actual_sha = sha256_file(fpath)
                    ok = actual_sha == expected_sha
                    data_report["files"][item[file_key]] = {
                        "exists": True,
                        "sha256_match": ok,
                        "actual_sha256": actual_sha,
                        "expected_sha256": expected_sha,
                        "size_mb": round(fpath.stat().st_size / (1024**2), 2),
                    }
                    if not ok:
                        errors.append(
                            f"SHA256 mismatch for {fpath}: actual={actual_sha}, expected={expected_sha}"
                        )
    print(json.dumps(data_report, ensure_ascii=False, indent=2), flush=True)

    token_audit: dict[str, Any] = {}
    if not args.skip_token_audit and tokenizer is not None and release_manifest is not None:
        cutoff = args.max_length if args.max_length is not None else int(release_manifest.get("cutoff_len", 5600))
        template_ok = bool((model_report.get("chat_template_check") or {}).get("ok"))
        print(f"\n=== 4. EXACT TOKENIZER LENGTH AUDIT (cutoff={cutoff}) ===", flush=True)
        for stage in ("entities", "relations"):
            item = release_manifest["stages"][stage]
            for label, file_key in ((stage, "file"), (f"smoke_{stage}", "smoke_file")):
                fpath = data_dir / item[file_key]
                if not fpath.is_file():
                    continue
                audit = _audit_jsonl_tokens(
                    fpath,
                    tokenizer,
                    stage=stage,
                    max_length=cutoff,
                    batch_size=args.batch_size,
                    use_render_prompt=template_ok,
                )
                token_audit[label] = audit
                q = audit["total_length_quantiles"]
                print(
                    f"  {label:16s}: rows={audit['rows']:5d} max={q.get('max', 0):4d}/{cutoff} "
                    f"p99={q.get('p99', 0):4d} p50={q.get('p50', 0):4d} "
                    f"over={audit['over_budget_count']} eos_in_tgt={audit['eos_in_completion_count']} "
                    f"passed={audit['passed']} ({audit['elapsed_seconds']}s)",
                    flush=True,
                )
                if not audit["passed"]:
                    errors.append(
                        f"Token audit failed for {label}: over_budget={audit['over_budget_count']}, "
                        f"eos_in_completion={audit['eos_in_completion_count']}, "
                        f"empty_violations={audit['empty_completion_violation_count']}"
                    )

    full_report = {
        "passed": len(errors) == 0,
        "errors": errors,
        "elapsed_seconds": round(time.time() - started, 2),
        "environment": env_report,
        "model": model_report,
        "data": data_report,
        "token_audit": token_audit,
    }
    report_path = Path(args.report_json)
    write_json(report_path, full_report, rank=0)
    print(f"\nPreflight report written to: {report_path}", flush=True)
    if errors:
        print("\nPREFLIGHT FAILED:", flush=True)
        for err in errors:
            print(f"  - {err}", flush=True)
        sys.exit(1)
    print("\nALL QWEN3.8-27B PREFLIGHT CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
